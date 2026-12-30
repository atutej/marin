# Train a DSpark draft from a completed SFT export

`experiments.post_training.drafting.dspark_sft` trains a Qwen3-style DSpark draft on
fixed assistant replies. It runs the frozen Grug teacher on the rendered token
IDs to collect hidden states. The trainer applies the teacher's final RMSNorm,
gated norm and output projection to compute the distillation targets.
[Offline DSpark experiment](https://github.com/marin-community/marin/issues/10227#2-experimental-setup)

| SFT teacher | Hidden size | Teacher layers | Draft feature taps | Pre-norm logits tap |
| --- | ---: | ---: | --- | ---: |
| Snowball | 2560 | 26 | 2, 12, 22 | 26 |
| Mochi | 6144 | 48 | 2, 24, 45 | 48 |

Taps count completed decoder blocks. The three feature taps feed the drafter.
The last tap feeds the frozen teacher logits head. Snowball uses three
full-attention Qwen3 layers and a 3,840-wide FFN. The default Mochi draft uses
one Qwen3 layer and a 4,096-wide FFN, with 521M weights excluding the shared
teacher embedding. Both drafts use a block size of 8, a rank-256 Markov head
and a confidence head. Training retains the most
frequent 32,000 supervised token IDs from training, with the corresponding
frozen teacher head rows. Training runs for the lesser of `max_steps` and
one packed epoch. Linear decay uses that same step count. The optimizer is
Muon and the loss weights are 0.1 CE and 0.9 total variation.
[Reference training recipe](https://github.com/atutej/spec-experiments/tree/85d1dd3d1f793153d3e6c2aeab3f3c940987fd9d/pipelines/speculator_training)

## Bind the regional inputs

Use a completed Snowball or Mochi SFT export with its tokenizer and chat
template. A Hub export needs only `"source": "hf://org/model@<full commit>"`.
Marin's model download step stages that commit in regional storage. For a
Marin export, give the completed artifact's fixed-version directory and the
HF subdirectory. The runner adopts the existing directory as a dependency.
An archived export with a non-calendar directory can set `teacher.artifact_version`.
Set `teacher.tokenizer_source` to an immutable `hf://org/repo@<full commit>`
when the teacher export stores its tokenizer separately.

Use a completed Marin artifact containing OpenAI-format or Datakit Harmony chat Parquet shards
under `train/` and `validation/`. The shards must provide `messages` and may
provide `chat_template_kwargs`. Set the mixture and holdout membership when
building that artifact.

Save the JSON recipe in the region of the inputs and Iris worker. Each
Marin input directory ends in its fixed version.

```json
{
  "teacher": {
    "family": "snowball",
    "source": "s3://<regional-bucket>/<snowball-sft>/<version>",
    "relative_path": "hf/step-<N>"
  },
  "hidden_states": "live_teacher",
  "data": "s3://<regional-bucket>/<chat-mix>/<version>",
  "max_steps": 100,
  "teacher_replicas": 2,
  "trainer_ranks": 2,
  "draft_layers": 3,
  "draft_intermediate_size": null
}
```

`hidden_states` says where training reads the teacher's hidden states. With
`live_teacher`, a vLLM teacher extracts them as training runs: Snowball's on the
training worker, the only source for Snowball, and Mochi's as its own Iris job
([Train Mochi against a live teacher](#train-mochi-against-a-live-teacher)). With
`cached_activations`, available for Mochi, the prefill stage stores them in
object storage first.
`draft_layers` and `draft_intermediate_size` set the draft's shape and are required;
a `null` width uses 1.5 times the teacher's hidden size. The recipe also accepts
`markov_rank` (default 256), `max_sequence_length` (default 32,768 tokens),
`max_anchors` (default 12,288), `seed` (default 42) and `checkpoint_every_steps`
(default 1000, see [Submit the Snowball Iris job](#submit-the-snowball-iris-job)). `feature_taps` lists the
teacher layers whose hidden states feed the draft, in increasing order and before the final layer; it defaults
to the family's taps, `[2, 12, 22]` for Snowball and `[2, 24, 45]` for Mochi. Each tap widens the draft's input
projection and the hidden states extracted per token. Set `MARIN_PREFIX` to a
durable regional output prefix and `RECIPE_URI` to the stored recipe.

```bash
uv run python -m experiments.post_training.drafting.dspark_sft --config "$RECIPE_URI"
uv run python -m experiments.post_training.drafting.dspark_sft --config "$RECIPE_URI" --stage preflight
uv run --extra cpu python -m experiments.post_training.drafting.dspark_sft --config "$RECIPE_URI" --stage prepare
```

The default command prints the artifact graph. CPU preflight checks the
teacher config, tensor headers, tokenizer, template, and the train and
validation shard locations. It reports the requested GPU count and trainer
ranks. Run `--stage prepare` on CPU
to stage an uncached Hub teacher. Planning and preflight check the promoted
vLLM wheel against the recipe's source pin.

## Train from tokenized SFT stores

A recipe can read the tokenized Levanter stores of an SFT run instead of a chat mix. Set `stores` in
place of `data`. Both teachers can use the same stores when they share the stores' tokenizer.

```json
{
  "teacher": {
    "family": "snowball",
    "source": "hf://<org>/<model>@<full commit>"
  },
  "hidden_states": "live_teacher",
  "stores": {
    "manifest": "<path or object storage URI of the store manifest>",
    "train_tokens": 10000000000,
    "validation_rows": 4000
  },
  "max_steps": 100000,
  "teacher_replicas": 4,
  "trainer_ranks": 2,
  "draft_layers": 3,
  "draft_intermediate_size": 7936
}
```

The manifest is a Levanter `LmDataConfig` JSON file, the format an SFT run trains from, so a recipe can
point at the manifest of the SFT run it distills. Its top-level `tokenizer` must match the teacher's: the
same vocabulary size, EOS token and assistant header. Preparation fails otherwise, because the stored token
IDs are only valid for that tokenizer. Set `teacher.tokenizer_source` when the teacher export stores its
tokenizer separately.

Preparation reads every component with a positive weight in `train_weights` from its train cache. A
component's `format` decides which of its tokens are supervised, as in Levanter training:

- `serialized_chat`: caches of rendered conversations that keep only token IDs. Every token from each
  assistant header (`assistant_prefix`, which must be the teacher's) up to the next message start is
  supervised, including the closing token. The EOS that tokenization appends after the last turn is not,
  because generation stops at the closing token and never reaches it.
- `chat`: the assistant mask stored with each conversation, or every token when `mask_user_turns` is off.
- `text`: every token.

`train_tokens` is the number of stored tokens to read, counted before clipping to `max_sequence_length`. It
is split over the components by weight, and each component's rows are taken at even spacing. A component
asked for more tokens than it holds is read whole. Weighting each component by its token count reads every
component at the same fraction. Levanter treats a manifest without `train_weights` as equal weights, and so
does preparation.

`validation_rows` rows form the validation split. A row is held out when the hash of its untrained prefix,
the tokens before its first supervised one, falls in the held-out share. For a conversation that prefix is
its prompt, so no training conversation shares a prompt with a validation one. A row supervised from its
first token, such as text, is keyed by its opening tokens instead. Held-out rows beyond `validation_rows`
are dropped. Preparation fails if the sample has fewer held-out rows than `validation_rows`.

Preflight reports the shard count, each component's sampled share and the held-out share. Choose
`teacher_replicas` and `trainer_ranks` for the hardware. A worker holds all its GPUs on one node.

## Prepare the Mochi agentic smoke mix

The preset binds the retained BF16 Mochi Hero SFT step 400,407 export and the
tokenizer pinned by the Mochi SFT recipe. The default three-step config uses a
small sample of Nemotron tool calls, Nemotron reasoning-off instruction turns,
and AgentTrove conversations. The first user prompt assigns each conversation
to one split. Tool definitions and observations reach the teacher as context,
and the template supervises assistant replies and tool calls. The mix samples
shards, row groups, and rows with a fixed seed. Each split interleaves sources
in proportion to their sampled conversation counts, using up to 256 tool-call,
256 instruction, and 128 AgentTrove conversations per selected shard.
[Mochi export record](https://github.com/marin-community/marin/issues/8089#issuecomment-6841382920)

```bash
export MARIN_PREFIX=s3://marin-us-east-08a/marin
uv run --extra cpu --extra dedup python -m experiments.post_training.drafting.dspark_sft \
  --preset mochi-agentic --stage prepare
uv run --extra cpu python -m experiments.post_training.drafting.dspark_sft \
  --preset mochi-agentic --stage preflight
```

## Prefill Mochi teacher activations

Submit two four-GB200 tasks. The distributed BF16 teacher runs with TP1 and
DP8/EP8. Each activation file lands on the leader, moves to the S3 scratch
bucket selected by `marin_temp_bucket`, and is removed locally after upload.
The bucket expires the files after three days. A completed cache can be reused
for 48 hours from the start of extraction. Cache identity includes the teacher,
prepared dataset, sample mode, tap layers, sequence limit, and extraction
runtime. You can go directly to draft fitting when a reusable cache exists.
Preflight reports the teacher GPU count as `prefill_gpus` and the fitting GPU
count as `gpus`.

Teacher prefill requests generate one token to return each activation file.
The cache progress log reports completed conversations and prompt tokens per
second, plus the mean time spent uploading an activation file.

The Marin hub issues temporary CoreWeave storage credentials to these jobs.

```bash
uv run iris --cluster=marin job run --no-wait \
  --job-name mochi-dspark-prefill --target-cluster cw-us-east-08a --region us-east-08a \
  --enable-extra-resources --replicas 2 --gpu GB200x4 \
  --cpu 48 --memory 768GB --disk 128GB --timeout 7200 \
  --sync-package marin-core --extra cpu -e TMPDIR /cache -e MARIN_PREFIX "$MARIN_PREFIX" \
  -- python -m experiments.post_training.drafting.dspark_sft --preset mochi-agentic --stage prefill
```

## Fit a Mochi draft from cached activations

After prefill completes, submit the fitting ArtifactStep on one GPU. Use
the same preset or recipe for both stages. Speculators reads
the activations as it batches examples. The RunAI loader caps each process's
CPU buffer at 8 GiB. The trainer stages only the teacher's embedding and final
gated head shards.

```bash
uv run iris --cluster=marin job run --no-wait \
  --job-name mochi-dspark-fit --target-cluster cw-us-east-08a --region us-east-08a \
  --enable-extra-resources --replicas 1 --gpu GB200x1 \
  --cpu 12 --memory 160GB --disk 128GB --timeout 7200 \
  --sync-package marin-core --extra cpu -e TMPDIR /cache -e MARIN_PREFIX "$MARIN_PREFIX" \
  -- python -m experiments.post_training.drafting.dspark_sft --preset mochi-agentic --stage train
```

Each preset is a complete recipe:

| Preset | Mix | Sample | Optimizer steps | Draft |
| --- | --- | --- | ---: | --- |
| `mochi-agentic` | smoke | 12 training and up to 4 validation conversations | 3 | one layer, 4,096 FFN |
| `mochi-agentic-epoch` | smoke | complete mix | 4,000 | one layer, 4,096 FFN |
| `mochi-agentic-50m` | 50M tokens | complete mix | 15,000 | one layer, 4,096 FFN |
| `mochi-agentic-50m-two-layer` | 50M tokens | complete mix | 15,000 | two layers, 6,144 FFN |

All presets use an 8,192-token sequence and up to 1,024 anchors. The step counts
cap one packed epoch. For another mix, step budget, or draft, write a JSON recipe
and pass it with `--config`. Teacher activations take 48 KiB per input
token in temporary object storage. Local scratch holds the files in flight,
the trainer environment, frozen weights, and the draft checkpoint.

`mochi-agentic-50m-two-layer` reproduces the 766M Mochi variant with two
Qwen3 layers and a 6,144-wide FFN. It uses the same teacher, data, vocabulary,
and training budget as `mochi-agentic-50m` and publishes a separate checkpoint.
Both drafts share one prepared Arrow artifact and the same teacher activation
cache, because the cache does not depend on the draft shape.
Mochi's one-rack RL presets use the qualified two-layer export from the interleaved
50M mix. [Mochi RL launch defaults](../references/rl-launching.md)

## Scale the Mochi mix to about 50M input tokens

`mochi-agentic-50m` samples up to 2,560 tool-call, 1,536 instruction, and 384
AgentTrove conversations per selected shard. These quotas are in rows, so the
token share also depends on conversation length. The mix uses the same
prompt-group holdout and interleaves both splits. It trains the 521M draft
for one packed epoch capped at 15,000 steps. Prepare on a CPU in `us-central2`, where the
original Nemotron shards live. The CPU job writes the sampled mix and
prepared Arrow data to the training region.

```bash
uv run iris --cluster=marin job run --no-wait \
  --job-name mochi-dspark-50m-prepare --region us-central2 \
  --enable-extra-resources --cpu 2 --memory 12GB --disk 48GB --timeout 3600 \
  --sync-package marin-core --extra cpu --extra dedup -e MARIN_PREFIX "$MARIN_PREFIX" \
  -- python -m experiments.post_training.drafting.dspark_sft --preset mochi-agentic-50m --stage prepare
```

After preparation succeeds, use the prefill and fitting commands with
`--preset mochi-agentic-50m` or `--preset mochi-agentic-50m-two-layer`, fresh
job names, and `--timeout 14400`. The
50M mix and its holdout use about 2.4 TiB of temporary object storage for
teacher activations.

## Train Mochi against a live teacher

A recipe with `"hidden_states": "live_teacher"` trains without the activation
cache. The training task runs the Mooncake master and the Speculators trainer
on `trainer_ranks` GPUs. It launches Mochi as its own Iris job on
`teacher_replicas` GB200 ranks, which inherits the task's region. The trainer asks
the teacher to prefill each sequence. The teacher writes the hidden states to
the Mooncake store, and the trainer reads them over RDMA and deletes them, so
nothing is written to object storage. The teacher job stops when training ends.
The trainer mirrors checkpoints and resumes as described for
[Snowball](#submit-the-snowball-iris-job).

The teacher serves the `mochi-sft-step400407` catalog entry with prefill
settings.

`mochi-live-smoke` runs three steps on 32K-token sequences from the Mochi SFT run's
tokenized stores, which CoreWeave jobs can read. It uses a 32-rank teacher (eight
GB200x4 tasks, EP32) and a four-GPU trainer, nine nodes in all.
Submit only the trainer task. The trainer reads over RDMA, and a single-task
GPU job sees its node's InfiniBand devices only with the cluster egress policy:

```bash
uv run iris --cluster=marin job run --no-wait \
  --job-name mochi-dspark-live --target-cluster cw-us-east-08a --region us-east-08a \
  --enable-extra-resources --replicas 1 --gpu GB200x4 --egress-policy egress_policy_cluster \
  --cpu 48 --memory 768GB --disk 256GB --timeout 14400 \
  --sync-package marin-core --extra cpu --extra dedup -e TMPDIR /cache -e MARIN_PREFIX "$MARIN_PREFIX" \
  -- python -m experiments.post_training.drafting.dspark_sft --preset mochi-live-smoke --stage train
```

### Train on several nodes

Set `trainer_ranks` to a multiple of four to train on `trainer_ranks / 4` GB200x4
nodes, and `teacher_jobs` to serve that many copies of the teacher. One EP16
teacher (`teacher_replicas: 16`) keeps about two trainer nodes busy, so use one
teacher job for every two trainer nodes. Submit one task per trainer node with
`--replicas` set to the `trainer_nodes` that preflight reports, and allow
retries so a preempted node restarts the job from its last checkpoint:

```bash
uv run iris --cluster=marin job run --no-wait \
  --job-name mochi-dspark-live --target-cluster cw-us-east-08a --region us-east-08a \
  --enable-extra-resources --replicas 4 --gpu GB200x4 --egress-policy egress_policy_cluster \
  --cpu 48 --memory 880GB --disk 512GB --timeout 0 --max-retries 3 \
  --sync-package marin-core --extra cpu --extra dedup -e TMPDIR /cache -e MARIN_PREFIX "$MARIN_PREFIX" \
  -- python -m experiments.post_training.drafting.dspark_sft --config "$RECIPE" --stage train
```

Task 0 leads: it runs the pipeline step, the Mooncake master and the teacher
jobs, and it alone mirrors checkpoints. The other tasks restore the mirrored
checkpoint, join its `torchrun` rendezvous, and train against the teacher
assigned to them. Each extra trainer node multiplies the global batch, so
scale `learning_rate` with it.

## Serve a Mochi draft

Serving Mochi drafts requires ShortConv state to survive rejected proposals.
The promoted wheel needs the upstream fix for that verification path.
[ShortConv verifier fix](https://github.com/marin-community/vllm/pull/140)

The Mochi fit stage publishes a SkyRL-ready checkpoint under `MARIN_PREFIX`
and prints a JSON object with its `source_uri` and `source_identity`. Add a `Draft`
to the preset's `optional_drafts` with that object as `model` and the verifier's initializer
step as `target`, then pass `--draft NAME`. Use the verifier that supplied
the teacher activations and its policy tokenizer. [RL launch options](rl-experiments.md)

## Submit the Snowball Iris job

Set `IRIS_TARGET_CLUSTER`, `IRIS_REGION`, `GPU_TYPE`, `GPU_COUNT` and
`DSPARK_DISK` for the worker. Request the GPU count printed by preflight on
one worker. Allow scratch space for the full teacher export, prepared Arrow
data and temporary build files, activations, and the training checkpoint.

```bash
uv run iris --cluster=marin job run --no-wait \
  --job-name offline-dspark --target-cluster "$IRIS_TARGET_CLUSTER" --region "$IRIS_REGION" \
  --enable-extra-resources --replicas 1 --gpu "${GPU_TYPE}x${GPU_COUNT}" \
  --cpu 32 --memory 256GB --disk "$DSPARK_DISK" --sync-package marin-core --extra cpu \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e TMPDIR /cache \
  -- python -m experiments.post_training.drafting.dspark_sft --config "$RECIPE_URI" --stage train
```

The worker runs the artifact graph and provisions the trainer from pinned
Speculators revision `77eaa2390cab54ff7e5315345137394ee44b7a98`. Marin's managed
vLLM environment provisions the promoted wheel and its CUDA toolchain.
The recipe partitions the worker's assigned GPUs between TP1 expert-parallel
teacher prefill and Speculators training. Teacher prefill uses FlashAttention
and Triton MoE, matching the Snowball rollout preset. The two processes
exchange hidden states over the worker's local filesystem.
The trainer uses Speculators' PyTorch implementation of the weighted CE/TV
loss to avoid a tracing error in the fused loss autotuner.

Preparation renders assistant masks with Levanter's SFT chat processor and
rejects sequences shared across splits after rendering. Runs with different
step budgets or GPU counts reuse the dataset. The worker checks split sizes
and counts the packed batches before staging the teacher weights.

A Snowball run survives preemption. Speculators saves a checkpoint every
`checkpoint_every_steps` optimizer steps (default 1000), and the worker mirrors
the newest two to `<draft output>/resume` on object storage. A retried attempt
restores the newest mirrored checkpoint and continues from that step. The
mirror is deleted after the draft is exported. At most `checkpoint_every_steps`
steps are lost per preemption. Mochi fits from cached activations do not mirror
checkpoints.

## Serve the draft

The Iris job prints the versioned `hf/` directory in object storage. It contains the
Speculators config, serving weights and vocabulary offsets. The runner
records dependency identities, configuration, package versions, actual
steps and validation metrics in the parent artifact's `.artifact.json`.
Stage the draft for vLLM and use the same teacher and tokenizer.
Launch the promoted Marin wheel for Snowball with
`--attention-backend FLASH_ATTN --moe-backend triton` and pass this JSON to
`--speculative-config`.

```json
{
  "method": "dspark",
  "model": "/absolute/path/to/published/hf",
  "num_speculative_tokens": 8,
  "draft_sample_method": "probabilistic",
  "rejection_sample_method": "standard"
}
```

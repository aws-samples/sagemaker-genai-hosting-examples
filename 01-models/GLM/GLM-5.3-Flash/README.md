# Hosting GLM-5.3-Flash on Amazon SageMaker AI

A self-contained notebook that builds a serving container, stages 306 GiB of weights into S3,
deploys `zai-org/GLM-5.3-Flash` to a SageMaker AI real-time endpoint, verifies it serves,
measures throughput and cost, and tears it down.

Every figure labelled *measured* came from an actual bring-up on `ml.p5en.48xlarge` in
`us-east-2`.

For the NVFP4 checkpoint on `ml.g7e.24xlarge` (4 GPUs, AWS vLLM DLC, no custom container), see
[NVFP4 on ml.g7e.24xlarge](#nvfp4-on-mlg7e24xlarge). Its figures come from EC2, not from a
SageMaker endpoint.

| | |
| --- | --- |
| Notebook | `GLM-5.3-Flash.ipynb` |
| Model | `zai-org/GLM-5.3-Flash`, 321 B total / 18 B active, natively FP8 |
| Weight footprint | **~306 GiB**, measured |
| Serving stack | vLLM OpenAI-compatible server in a custom container |
| Validated instance | `ml.p5en.48xlarge` (8x H200 SXM 141 GiB) |
| Validated topology | TP=4, DP=2, expert parallel on, so EP=8 |

---

## Prerequisites

- An AWS account with SageMaker AI access, and **quota for an 8-GPU instance type**.
- An execution role carrying `AmazonSageMakerFullAccess`.
- A Hugging Face token with access to the model repo, stored in Secrets Manager.
- `boto3`. Nothing else; the notebook has no dependency on the wider repo.

```bash
pip install boto3
jupyter lab GLM-5.3-Flash.ipynb
```

Credentials come from the default chain. Set `PROFILE` in step 1 if you use a named profile.
Account ID, bucket name, role ARN, and ECR URI are all derived at runtime from
`sts:GetCallerIdentity`, so there is nothing account-specific to edit.

### Name three resources carefully

The managed IAM policies are prefix-scoped. Get these names right and you need no custom policy.

| resource | must be named | why |
| --- | --- | --- |
| ECR repository | `sagemaker-*` | the CodeBuild service role permits ECR push only on `repository/sagemaker-*` |
| S3 staging bucket | contains `sagemaker` | `AmazonSageMakerFullAccess` scopes S3 object access to `*sagemaker*` |
| Secrets Manager secret | `AmazonSageMaker-*` | that policy scopes `GetSecretValue` to `secret:AmazonSageMaker-*` |

That CodeBuild role is not granted `ecr:DescribeImages`, so treat any post-push verification
call as advisory rather than authoritative. The notebook does.

---

## The nine steps

| step | what it does | run time |
| --- | --- | --- |
| 1 | Configure the session | instant |
| 2 | Check the model's memory footprint | seconds |
| 3 | See which one-time setup is already done | seconds |
| 4 | Build and push the serving container | ~10 min |
| 5 | Stage 306 GiB of weights into S3 | ~15 min |
| 6 | Deploy the endpoint | ~15 min |
| 7 | Confirm the engine came up as intended | seconds |
| 8 | Send requests, measure throughput and cost | ~25 min |
| 9 | Delete everything | ~5 min |

Steps 4 and 5 are one-time. Once the image and the weights exist, step 3 detects them and later
runs go straight to step 6.

Measured on the real run: **305.8 GiB staged in 14.8 min at 353 MiB/s**, weight load 40.2 s,
engine init 404.4 s.

### Cost controls

Steps 4 and 5 provision billable resources, so both are gated:

```python
RUN_BUILD = False   # CodeBuild minutes
RUN_STAGE = False   # an ml.m5.12xlarge Processing job
```

Running every cell cannot start either by accident.

**Step 6 is not gated and provisions an 8-GPU endpoint.** Read it before running it.

---

## Requirements that drive the design

### 306 GiB of weights is a hard floor

The model must be fully resident before it serves a token, which is what forces 8 GPUs. It is
independent of how much throughput you need. There is **no 4-GPU H200 instance** on SageMaker or
EC2; `p5e` and `p5en` ship only as `48xlarge`. So an 8-GPU shape is the minimum viable
deployment even for modest traffic, and configuring TP=4 would leave four GPUs idle at the same
hourly rate.

### Weights must be a local directory, not a Hub repo id

This architecture's multimodal processor reads `processor_config.json` from a local path, so
`SM_VLLM_MODEL` must point at `/opt/ml/model` backed by an S3 prefix.

Staging first also splits the work across two separate budgets, both capped at **3600 s** by the
service: `ModelDataDownloadTimeoutInSeconds` for the S3 copy and
`ContainerStartupHealthCheckTimeoutInSeconds` for engine init. Pulling weights at container start
races both inside one budget.

For any container that does resolve from the Hub at load time, including DJL LMI driven by
`HF_MODEL_ID`, set the download filter so config and processor files come along with the weights:

```
HF_HUB_DOWNLOAD_ALLOW_PATTERNS = *.json,*.jinja,*.safetensors,*.model,*.txt,*.py
```

The notebook sets this by default.

### DP raises KV capacity, TP does not

The most important sizing fact. MLA caches a compressed latent that is not head-partitioned, so
vLLM **replicates it on every tensor-parallel rank**. Measured at TP=8:

```
82.07 GiB / 7,253,058 tokens = 11.86 KiB per token
```

That pool is one GPU's KV memory, not eight. So raising TP duplicates the same cache more times,
while raising DP adds distinct caches. Confirmed twice: DP=2 raised total usable KV from
7,253,058 to **9,857,994 tokens** even with utilisation reduced from 0.90 to 0.85.

To check this on any new config, divide `Available KV cache memory` by `GPU KV cache size` and
see whether the pool tracks one GPU or all of them.

### DP=2 is not two replicas

A costly misreading. The 288 routed experts shard **exactly once** across all 8 GPUs; only
attention and dense weights duplicate per DP group. Per-GPU weight cost moves 38.3 to 39.9 GiB
between TP=8 and TP=4/DP=2, which is why you choose topology on throughput rather than memory.

One endpoint, one instance, one copy of the expert weights. **Setting DP=1 does not reduce the
bill.**

Related: vLLM derives expert-parallel width, **EP = TP x DP**, so "TP=4, EP=2" is not
expressible. And `--max-num-seqs` is **per DP replica**.

### Other constraints

- **Do not set `VolumeSizeInGB`.** These instance types ship local NVMe and SageMaker rejects the
  parameter for instance types that provide their own instance storage.
- **`kv-cache-dtype` must not be an fp8 value** on this path (`ml.p5en.48xlarge`, the
  `glm53-flash` dev image). This model is NoPE MLA (`qk_rope_head_dim: 0`), which the FP8 MLA
  cache kernel does not support. Leave it at `auto`. The g7e path below uses a different
  attention backend and vLLM version; see its notes.
- **Capacity is not quota.** An 8-GPU request can return `InsufficientInstanceCapacity` with
  quota to spare, and it takes about 31 minutes to surface. `InstancePools` gives ordered
  fallback across up to 5 types but yields one endpoint on whichever type had capacity, so it
  cannot pin a type for comparison work. Training plans reserve capacity but must target
  resource `endpoint`, and are p-family only.

---

## Configuration reference

All engine tuning happens through the Model's `Environment` map. The container entrypoint
translates every `SM_VLLM_<FLAG>` variable into `--<flag>` for `vllm serve`, and
`SM_VLLM_MODEL` into the positional argument. **No image rebuild is needed to change context
length, batch size, or topology.**

| variable | validated value | notes |
| --- | --- | --- |
| `SM_VLLM_MODEL` | `/opt/ml/model` | a local directory, never a repo id |
| `SM_VLLM_TENSOR_PARALLEL_SIZE` | `4` | |
| `SM_VLLM_DATA_PARALLEL_SIZE` | `2` | attention replicas |
| `SM_VLLM_ENABLE_EXPERT_PARALLEL` | `true` | with TP=4, DP=2 gives EP=8 |
| `SM_VLLM_MAX_MODEL_LEN` | `32768` | native window is 1,048,576 |
| `SM_VLLM_MAX_NUM_SEQS` | `128` | per DP replica, so 256 total |
| `SM_VLLM_GPU_MEMORY_UTILIZATION` | `0.85` | |
| `SM_VLLM_MAX_NUM_BATCHED_TOKENS` | `8192` | chunked-prefill chunk size |
| `SM_VLLM_KV_CACHE_DTYPE` | `auto` | see above |

---

## Measured results

`ml.p5en.48xlarge`, TP=4/DP=2/EP=8, 8192 in / 256 out, streaming.

| concurrency | TTFT p50 | TTFT p90 | ITL p50 | output tok/s | req/s |
| --- | --- | --- | --- | --- | --- |
| 16 | 1428 ms | 12,316 ms | 20.1 ms | 311 | 1.2 |
| 32 | 979 ms | 4,672 ms | 25.0 ms | 842 | 3.3 |
| 64 | 634 ms | 2,724 ms | 32.3 ms | 1,458 | 5.7 |
| 128 | **415 ms** | 1,561 ms | 43.4 ms | **2,359** | 9.3 |

Benchmarked with **Amazon SageMaker AI optimized generative AI benchmarking**. Drive it through
the `CreateAIBenchmarkJob` API rather than the SDK wrapper: `concurrency` accepts a list so one
job sweeps every level, results persist in S3 independently of the job, and it returns
end-to-end latency percentiles the wrapper omits.

### Reading these numbers correctly

**The GPUs were saturated throughout.** CloudWatch showed **94 to 99% per-GPU utilisation from
the first minute of load, at every concurrency level including 16**. The rise from 311 to 2,359
tok/s came from better batching efficiency on already-busy GPUs, not from filling idle silicon.
A "percentage of peak throughput" therefore describes batch occupancy, not reclaimable hardware.

Note that SageMaker's `GPUUtilization` is **summed across GPUs**, so the ceiling on an 8-GPU
instance is 800%. Divide, or the numbers look impossible.

**The tail is 9x the median at low concurrency.** TTFT p50 1428 ms against p90 12,316 ms at
concurrency 16, with warm-up in place. With 8192-token inputs and `--max-num-batched-tokens 8192`
only one prefill fits per scheduler step, so a queued request waits whole prefill cycles. If your
traffic sits at low concurrency, raising `--max-num-batched-tokens` is the lever to test.

**Every output token above is a reasoning token.** The model defaults to `reasoning_effort=max`,
and this workload capped output at 256 tokens while a max-effort response has a p50 of about
2053. Responses were therefore truncated inside the reasoning trace. Throughput and cost figures
describe reasoning-token production, and TTFT is time to the first *reasoning* token. ITL is
unaffected.

`reasoning_effort` is a **per-request** field, so it can be tuned per call:

```json
{"model": "glm-5.3-flash", "messages": [...], "reasoning_effort": "low"}
```

Measured separately at concurrency 16 with a 2048-token cap, `max` emits **1.46x** the output
tokens of `low` on identical prompts. That is a lower bound, because 66% of `max` responses still
reached the cap. There is **no quality evaluation** across effort levels, only token counts.

---

## Cost

Derived from the measured throughput at $72.795/hr in `us-east-2`, assuming a continuously
loaded endpoint.

| concurrency | $/1M output tokens |
| --- | --- |
| 16 | 65.02 |
| 32 | 24.02 |
| 64 | 13.87 |
| 128 | **8.57** |

Duty cycle governs real cost per token far more than any engine setting. An endpoint at 25%
utilisation costs four times these figures per token.

Step 9 deletes the endpoint, then the config, then the model. **An idle endpoint bills at the
full hourly rate**, roughly $1,750 a day at this instance type, so run it.

One Pricing API detail: SageMaker uses the **`instanceName`** attribute, not `instanceType`.
Filtering on `instanceType` returns zero results with no error. The Pricing API also lives in
`us-east-1` regardless of the region you are pricing.

---

## Scope and limits

- **One workload shape**, 8192 in / 256 out. A 256-in / 2048-out chat workload spends far more of
  the GPU on decode and would produce very different figures. These numbers do not transfer.
- **One run per point.** No confidence intervals. Roughly 40% run-to-run variance was observed in
  TTFT at low concurrency.
- **Prefix-cache assisted.** 79.2% of prompt tokens were served from vLLM's prefix cache, so a
  workload with genuinely unique prompts would be slower and cost more per token.
- **Single instance, no autoscaling.** No allowance for the provisioning plus model load a new
  instance needs before serving, and startup time is excluded from the cost figures.
- **`ml.p5en.48xlarge` only.** No cross-hardware comparison; other instance types were attempted
  but never obtained capacity.
- **No quality evaluation** of any kind, at any `reasoning_effort` level.

---

## NVFP4 on ml.g7e.24xlarge

[`RedHatAI/GLM-5.3-Flash-NVFP4`](https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4) quantizes
the MoE expert weights and activations to NVFP4 (compressed-tensors) and keeps the rest of the
checkpoint as in the FP8 source. At **184.3 GiB** it fits on the four 96 GB GPUs of
`ml.g7e.24xlarge` (NVIDIA RTX PRO 6000 Blackwell Server Edition, SM120, PCIe) at TP=4, and the
stock **AWS vLLM DLC 0.33.0** serves it, so there is no image to build.

> **Validation status.** Validated on EC2 `g7e.24xlarge` with the same vLLM version; the endpoint
> path was not run end to end. The EC2 runs used upstream `vllm/vllm-openai:v0.33.0` (vLLM 0.33.0,
> FlashInfer 0.7.2.post1) with the engine flags below. The DLC ships the same vLLM release, and
> that shared version is the basis for this path; the DLC image itself was not booted.

| | `ml.p5en.48xlarge` (above) | `ml.g7e.24xlarge` |
| --- | --- | --- |
| Notebook | `GLM-5.3-Flash.ipynb` | `GLM-5.3-Flash-NVFP4-g7e.ipynb` |
| Checkpoint | `zai-org/GLM-5.3-Flash`, FP8, ~306 GiB | `RedHatAI/GLM-5.3-Flash-NVFP4`, 22 files, 197,881,160,019 bytes (184.3 GiB) |
| Image | custom, built from `vllm/vllm-openai:glm53-flash` | AWS vLLM DLC `vllm:0.33.0-gpu-py312-cu130-ubuntu24.04-sagemaker` |
| GPUs | 8x H200 141 GiB | 4x RTX PRO 6000 Blackwell 96 GB |
| Topology | TP=4, DP=2, EP=8 | TP=4 |
| KV cache dtype | `auto` | `fp8` |
| Weight staging | Processing job in the notebook | CodeBuild, `buildspec-weights-nvfp4.yml` |

### Requirements

- **Image** `763104351884.dkr.ecr.<region>.amazonaws.com/vllm:0.33.0-gpu-py312-cu130-ubuntu24.04-sagemaker`.
  The tag is published in `us-east-1`, `us-east-2` and `us-west-2` (checked 2026-12-01).
  SageMaker pulls it directly from the AWS DLC registry.
- **Inference AMI `al2023-ami-sagemaker-inference-gpu-4-1`** (driver 580 / CUDA 13), which matches
  the DLC's CUDA 13 build.
- **Quota for `ml.g7e.24xlarge for endpoint usage`.** The default is 0; request an increase in
  Service Quotas before you start.
- An execution role that trusts `sagemaker.amazonaws.com`, with read access to the weights bucket
  and CloudWatch Logs write access. In SageMaker Studio the notebook resolves the Studio role;
  elsewhere, set `ROLE` in step 1.
- **One Region** for the weights bucket and the endpoint.

### Stage the weights to S3

An AWS CodeBuild job streams each file from the Hugging Face Hub straight to S3, checks every
object's size against the Hub metadata, and skips files already staged, so it is safe to re-run.
The same job stages the DeepSeek-V4.1 and Reflection Beam examples in this repository; its run
time for this checkpoint was not measured. The weights are public (MIT), so no token is required.

```bash
export AWS_REGION=<YOUR_REGION>                   # same Region as the endpoint
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export BUCKET=<YOUR_BUCKET>                       # must exist, same Region
export HF_REPO=RedHatAI/GLM-5.3-Flash-NVFP4
export WEIGHTS_PREFIX=models/glm-5.3-flash-nvfp4

aws iam create-role --role-name glm53-flash-nvfp4-codebuild \
  --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"codebuild.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam put-role-policy --role-name glm53-flash-nvfp4-codebuild --policy-name weights-staging \
  --policy-document '{"Version":"2012-10-17","Statement":[
    {"Effect":"Allow","Action":["s3:GetObject","s3:PutObject","s3:DeleteObject","s3:AbortMultipartUpload","s3:ListBucket"],
     "Resource":["arn:aws:s3:::'"${BUCKET}"'","arn:aws:s3:::'"${BUCKET}"'/*"]},
    {"Effect":"Allow","Action":["logs:CreateLogGroup","logs:CreateLogStream","logs:PutLogEvents"],
     "Resource":"arn:aws:logs:'"${AWS_REGION}"':'"${ACCOUNT_ID}"':log-group:/aws/codebuild/*"}]}'
export CB_ROLE_ARN=$(aws iam get-role --role-name glm53-flash-nvfp4-codebuild --query Role.Arn --output text)
sleep 15  # IAM propagation

zip /tmp/glm53-nvfp4-src.zip buildspec-weights-nvfp4.yml
aws s3 cp /tmp/glm53-nvfp4-src.zip s3://${BUCKET}/build/glm53-nvfp4-src.zip

aws codebuild create-project \
  --name glm53-flash-nvfp4-weights \
  --source "type=S3,location=$BUCKET/build/glm53-nvfp4-src.zip,buildspec=buildspec-weights-nvfp4.yml" \
  --artifacts type=NO_ARTIFACTS \
  --service-role "$CB_ROLE_ARN" \
  --timeout-in-minutes 240 \
  --environment "type=LINUX_CONTAINER,image=aws/codebuild/amazonlinux-x86_64-standard:5.0,computeType=BUILD_GENERAL1_LARGE,environmentVariables=[{name=HF_REPO,value=${HF_REPO}},{name=BUCKET,value=${BUCKET}},{name=PREFIX,value=${WEIGHTS_PREFIX}}]"

aws codebuild start-build --project-name glm53-flash-nvfp4-weights
```

The result is the uncompressed checkpoint under `s3://${BUCKET}/models/glm-5.3-flash-nvfp4/`,
which SageMaker mounts read-only at `/opt/ml/model`. Set `BUCKET` and `WEIGHTS_PREFIX` in step 1
of the notebook; step 3 checks that all 22 files, including `processor_config.json`, are there.

### Configuration

The DLC maps `SM_VLLM_<FLAG>` environment variables to `vllm serve --<flag>`:

| variable | value | notes |
| --- | --- | --- |
| `SM_VLLM_MODEL` | `/opt/ml/model` | a local directory, never a repo id |
| `SM_VLLM_TENSOR_PARALLEL_SIZE` | `4` | |
| `SM_VLLM_KV_CACHE_DTYPE` | `fp8` | measured on g7e with vLLM 0.33; see below |
| `SM_VLLM_MAX_MODEL_LEN` | `131072` | also booted at `262144` and `1048576` |
| `SM_VLLM_MAX_NUM_SEQS` | `64` | |
| `SM_VLLM_GPU_MEMORY_UTILIZATION` | `0.90` | |
| `SM_VLLM_TRUST_REMOTE_CODE` | `true` | |
| `SM_VLLM_REASONING_PARSER` | `glm45` | from the model card; not used in the EC2 runs |
| `SM_VLLM_TOOL_CALL_PARSER` | `glm47` | with `SM_VLLM_ENABLE_AUTO_TOOL_CHOICE=true`; not used in the EC2 runs |
| `VLLM_ENGINE_READY_TIMEOUT_S` | `3600` | plain env, so a slow first start is not cut off early |

vLLM detects the NVFP4 format from the checkpoint, so no `--quantization` flag is needed. The
endpoint configuration sets 3600 s `ModelDataDownloadTimeoutInSeconds` and
`ContainerStartupHealthCheckTimeoutInSeconds`, the service caps.

**fp8 KV cache.** The p5en finding above stands for that hardware and image. On g7e with vLLM
0.33.0, vLLM selected the `FLASHINFER_MLA_SPARSE_SM120` attention backend with its `fp8_ds_mla`
cache format, and `--kv-cache-dtype fp8` booted at all three context lengths and passed the checks
below. Treat it as a measurement for this GPU and vLLM version only.

**Capacity.** `ml.g7e.24xlarge` capacity can be scarce even with quota, and a request can fail
with `InsufficientInstanceCapacity`. Retry later or in another Region, or set
`FALLBACK_TO_48XLARGE = True` in the notebook. That creates a second model with TP=8 and lists
both types in `InstancePools`, so SageMaker tries `ml.g7e.24xlarge` first:

```python
"InstancePools": [
    {"InstanceType": "ml.g7e.24xlarge", "Priority": 1, "ModelNameOverride": model_name_tp4},
    {"InstanceType": "ml.g7e.48xlarge", "Priority": 2, "ModelNameOverride": model_name_tp8},
],
```

The `ml.g7e.48xlarge` TP=8 configuration was not tested for this model.

### Measured on EC2 g7e.24xlarge

`g7e.24xlarge`, `us-east-2`, 2026-11-25, `vllm/vllm-openai:v0.33.0`, the flags above at
`--max-model-len 131072` unless noted, served directly against the engine. **These are not
SageMaker endpoint measurements.**

| | measured |
| --- | --- |
| Weights per GPU | 45.8 GiB |
| Engine start | ~6-7 min to healthy (382-413 s), of which ~31 s weight load from local NVMe |
| KV cache, `--max-model-len 131072` | 3,801,088 tokens, 29x concurrency at 131,072 |
| KV cache, `--max-model-len 262144` | 4,101,285 tokens |
| KV cache, `--max-model-len 1048576` | 4,324,813 tokens, 4.1x concurrency at 1,048,576 |
| Correctness | 5/5 short-answer and long-prompt checks, finite log-probabilities |
| Needle retrieval (1M config, thinking off) | PASS at 128K, 247K, 511K, 904K and 1.04M prompt tokens (13 / 23 / 50 / 99 / 118 s) |

Throughput with [AIPerf](https://github.com/ai-dynamo/aiperf): 12,682 input / 5,338 output
tokens per request, streaming, all of a level's requests (4 / 16 / 32 / 64) sent at once.

| concurrency | output tok/s (total) | per request | TTFT avg | ITL avg |
| --- | --- | --- | --- | --- |
| 1 | 107.6 | 108 | 1.13 s | 9.1 ms |
| 8 | 482.1 | 60 | 4.84 s | 15.7 ms |
| 32 | 906.1 | 28 | 18.4 s | 31.8 ms |
| 64 | 1,210.5 | 19 | 36.1 s | 45.9 ms |

0 request errors and 0 GPU Xid errors. **TTFT includes prefill queueing**: every request of a
level arrives at once, so most wait behind other 12.7K-token prefills. Compare ITL and
throughput rather than TTFT.

### Cost

`ml.g7e.24xlarge` lists at $20.7152/hr for real-time hosting in `us-east-2` (Pricing API,
2026-12-01), roughly $497 a day, against $72.795/hr for `ml.p5en.48xlarge`. The two paths were
measured on different workloads, so this README does not compare cost per token. Run the
notebook's cleanup cell when you are done.

### Scope and limits

- **EC2 only.** The SageMaker endpoint path (DLC image, inference AMI, S3 mount, `/invocations`)
  was not run end to end. The EC2 host also ran a newer NVIDIA driver (595) than the inference AMI
  (580).
- **One workload shape** and one run per point, 4 to 64 requests per level.
- **No quality evaluation** beyond the correctness and needle checks; see the model card for the
  NVFP4 checkpoint's accuracy results.
- **Text only.** Image inputs were not tested on this path.
- **Parsers not exercised.** The EC2 runs used no reasoning or tool-call parser, so the parsed
  response format and tool calling are untested.

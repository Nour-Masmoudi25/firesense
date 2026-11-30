# FireSense Tunisie — AWS runbook (hand-off)

Goal: run on AWS what already runs locally. **Everything here is un-run on AWS**: the local pieces were
tested, the AWS commands were not (the first account was blocked in verification). Where something is
unverified, it says so. If a step fails, stop and read the error instead of retrying blindly.

## Rules (from the project brief)
1. **Ask the team before launching anything that costs money**, and state the estimated cost first.
2. Never put keys in the repo. The repo is public. Use `aws configure --profile firesense` (keys stay outside the repo).
3. At the end of **every** session run `python scripts/aws_cleanup.py --region <region>` (read-only) and, if it lists
   something that costs, run it again with `--delete`.
4. Don't join AWS Organizations / Control Tower: on the Free plan this switches the account to the Paid plan.
5. Free plan accounts close when the credits or the term run out. Keep everything important in GitHub.

## What already exists in the repo
| File | What it does | Tested |
|---|---|---|
| `ml/sm_train.py` | Training in SageMaker "script mode"; also runs locally | locally, on made-up data |
| `ml/sm_inference.py` | `model_fn / input_fn / predict_fn / output_fn` for an endpoint | locally, on made-up data |
| `scripts/aws_cleanup.py` | Finds paid resources left running, deletes on `--delete` | only against a fake boto3 |
| `share/*.csv.gz` | Dataset, predictions, grid (run `python scripts/unpack_share.py`) | yes |

Local check of the two scripts (no AWS needed):
```
python scripts/unpack_share.py
python ml/sm_train.py                # writes models/risk_model.joblib, prints valid_auc_pr
```

## Step 0 — Is the account usable? (free, read-only; use CloudShell or the CLI)
```
aws sts get-caller-identity
aws sagemaker list-domains --region <region>
aws bedrock list-foundation-models --region <region> --query "modelSummaries[0:5].modelId"
aws service-quotas list-service-quotas --service-code sagemaker --region <region> --query "Quotas[?contains(QuotaName,'ml.m5.large')].[QuotaName,Value]" --output text
```
- "Access denied" / "not supported" = the plan or account blocks that service. Stop and tell the team.
- A quota of **0** for `ml.m5.large` (training job usage / endpoint usage) = request an increase before Step 3.
- Pick **one region** for everything (a region where Bedrock models are available; check in Step 0).

## Step 1 — S3 bucket and data (cost: negligible, ~16 MB)
```
aws s3 mb s3://firesense-<something-unique> --region <region>
aws s3 cp share/dataset.csv.gz s3://firesense-<something-unique>/train/dataset.csv.gz
```

## Step 2 — Execution role for SageMaker
Create an IAM role that SageMaker can assume, with `AmazonSageMakerFullAccess` and read/write on your bucket only.
(Console: IAM → Roles → Create role → trusted entity "SageMaker".) Note its ARN.

## Step 3 — Training job (cost: cents, see table)
Run `ml/sm_train.py` as a training job: source folder `ml/`, command `python sm_train.py`, instance `ml.m5.large`,
input channel `train` = `s3://<bucket>/train/`, 1 instance, **stopping condition 15 minutes** (a safety cap).
The job writes `risk_model.joblib` to S3 (`model.tar.gz`).

How to launch is the unverified part. Two documented ways, check which SDK version you have:
- SageMaker Python SDK **v3**: `ModelTrainer` + `SourceCode` + `Compute` + `InputData` — worked example in the AWS blog
  [Bring your own model with Amazon SageMaker AI script mode in SDK v3](https://aws.amazon.com/blogs/machine-learning/bring-your-own-model-with-amazon-sagemaker-ai-script-mode-in-sdk-v3/)
  (`pip install "sagemaker>=3.0"`). The blog does not show every import; take them from its GitHub repo.
- Scikit-learn page of the SageMaker docs: [Resources for using Scikit-learn with Amazon SageMaker AI](https://docs.aws.amazon.com/sagemaker/latest/dg/sklearn.html).
You also need the **region-specific SageMaker scikit-learn container image URI** (look it up in the AWS docs for your region;
do not guess it).

If the job fails, read its CloudWatch log first; the script prints `valid_auc_pr: 0.1562`-style lines.
Expected result with our data: validation AUC-PR about 0.156, ROC-AUC about 0.85.

## Step 4 — Endpoint: create, call ONCE, delete (cost: the risky one)
Serve with `ml/sm_inference.py` (same scikit-learn container, `model.tar.gz` from Step 3). Instance `ml.m5.large`, 1 instance.
Test request (one zone-day; every feature in `FEATURES + FIRE_FEATURES` must be present):
```json
{"records": [{"tmax": 36.1, "rh_min": 18, "...": "..."}]}
```
Expected reply: `{"predictions": [{"risk": 0.031, "level": "modéré"}]}`.
**Delete the endpoint right after the test** (endpoint, endpoint config and model), then run `scripts/aws_cleanup.py`.
Only keep it up during the demo, and delete it afterwards.

## Step 5 — Bedrock for the agent
Enable access to a model in the Bedrock console (Model access / model catalog), then call it from Python with
`boto3.client("bedrock-runtime").converse(...)`. The agent must **never predict itself**: it calls the model (endpoint or
local) and only explains the result. Bedrock has no idle cost; you pay per token.

## Step 6 — Clean up
```
python scripts/aws_cleanup.py --region <region>            # list
python scripts/aws_cleanup.py --region <region> --delete   # stop/delete (asks for OUI)
```

## Cost estimate (approximate — verify before launching)
Only two numbers below come from AWS pages read for this project: the SageMaker pricing page states a free tier
(first 2 months: 50 h training and 125 h real-time inference on m4/m5.xlarge, 250 h `ml.t3.medium` notebooks), and
its processing example prices `ml.t3.medium` at $0.05/h (US East). **The `ml.m5.large` rates below are from memory (about
$0.10–0.13 per hour in US East) and were not confirmed; check the pricing page / AWS Pricing Calculator for your region.**

| Step | What | Time | Estimated cost |
|---|---|---|---|
| 1 | S3 (16 MB) | permanent | well under $0.01/month |
| 3 | Training job, `ml.m5.large` | ~5–10 min | cents |
| 4 | Endpoint, `ml.m5.large`, for the test and demo | 1–2 h | about $0.10–0.30 |
| 4 | **Endpoint forgotten for a month** | 730 h | **roughly $80–95** — nearly your whole $100 credit |
| 5 | Bedrock calls for the demo | few hundred calls | cents to about $1 (depends on the model) |

Total for a clean run: well under $2. The only way to waste the credit is an endpoint, a Studio app or a NAT gateway
left running, which is exactly what `aws_cleanup.py` is for.

## For the report — built vs designed
State plainly which of these ran on AWS and which were only validated locally. Do not claim an AWS step that never ran.

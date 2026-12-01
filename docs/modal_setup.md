# Modal setup

One shared Modal workspace holds everything: the Volume with features and
checkpoints, the Hugging Face secret, and every job's logs. Eugene owns it.

## Seats: read this first

Modal's free **Starter** plan has **3 workspace seats**, $30/month of credits and up to
10 GPUs at once. We are four. Options, in order of preference:

1. Seats go to the people who launch jobs most: **Eugene (owner), Henry K (data prep),
   Henry O (training)**. Liza's Whisper and eval jobs run from one of these three accounts
   (pair with Henry O), or she takes Henry K's seat once data prep is finished.
2. Modal has a startups & academics credit programme (linked from <https://modal.com/pricing>).
   It may be paused at times. If it's open, apply with the workspace name. Credits go to an
   organisation workspace, not a personal one.
3. The Team plan ($250/month) removes the limit. Not worth paying for a prosit.

The free $30 of monthly credit may need a payment method on file before it's fully
available. Set the spending limit (step A3) so the card is never charged beyond that.

Never share Modal tokens between people.

## A. Owner setup (Eugene, once)

1. Sign up at <https://modal.com> and create a workspace (e.g. `ayamra-asr`).
2. **Settings → Members**: invite Henry K and Henry O by email.
3. **Settings → Usage & Billing**: set a monthly spending limit (start at the free $30)
   so nothing runs up a bill.
4. Accept the AfriSpeech-200 terms on Hugging Face:
   <https://huggingface.co/datasets/intronhealth/afrispeech-200> (it is gated).
5. Create a **read** token at <https://huggingface.co/settings/tokens>, then create the
   workspace secret. Secrets are shared by the whole workspace, so one person does this:

   ```bash
   modal secret create huggingface HF_TOKEN=hf_xxx
   ```

6. The Volume `ayamra-asr-data` is created automatically the first time any job runs.

## B. Member setup (everyone, about 10 minutes)

```bash
git clone https://github.com/ASU-MICS-2028/nlp-group-3-prosit-3
cd nlp-group-3-prosit-3
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pytest                                                   # 4 passed

modal setup                     # opens the browser to log in
modal profile list              # if you have several workspaces...
modal profile activate ayamra-asr
```

Then run the smoke test from the repo root:

```bash
modal run modal_app/smoke.py
```

It checks the Volume, the HF secret and dataset access, and runs our feature
pipeline on 3 real clips. It should end with `ALL CHECKS PASSED`.

| Error | Fix |
|---|---|
| `Secret 'huggingface' not found` | Step A5 not done, or you are on the wrong workspace (`modal profile activate`) |
| `401` / `gated dataset` | The token's HF account hasn't accepted the dataset terms (A4) |
| `No module named 'ayamra_asr'` | You skipped `pip install -e .`, or you're not running from the repo root |
| `trust_remote_code` / loading-script error | `datasets` must stay below 4.0 (pinned in requirements.txt) |

## C. Henry K's first jobs (Data & Features)

```bash
# 1. tiny end-to-end run: 200 clips per split, a few minutes
modal run modal_app/prepare_data.py --name tiny --limit 200

# 2. check the output
modal volume ls ayamra-asr-data features/tiny/train | head
modal volume get ayamra-asr-data features/tiny/train/manifest.jsonl ./data/

# 3. Ghana subset to develop on (long: --detach keeps it running if you close the laptop)
modal run --detach modal_app/prepare_data.py --name gh --country GH
```

Once `tiny` exists, Henry O can smoke-test training straight away:

```bash
modal run modal_app/train.py --run-name smoke --features tiny --epochs 1
```

## Everyday commands

```bash
modal app list                          # what's running
modal app logs <app-id>                 # follow a detached job
modal app stop <app-id>                 # stop something you forgot
modal volume ls ayamra-asr-data /       # browse the Volume
```

Volume layout:

```
/features/<name>/{train,dev,test}/   manifest.jsonl + feats/*.pt   (data lead)
/checkpoints/<run>/                  best.pt, last.pt, history.json (modeling lead)
/eval/<run>/                         WER reports                    (eval lead)
/hf_cache/                           Hugging Face download cache
```

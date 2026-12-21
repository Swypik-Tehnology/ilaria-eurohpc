#!/bin/bash
#SBATCH --job-name=fpc-eval-v1
#SBATCH --account=ehpc955
#SBATCH --qos=acc_debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --signal=TERM@60
#SBATCH --output=/gpfs/scratch/ehpc955/imc/logs/%x-%j.batch.log
#SBATCH --open-mode=append
#SBATCH --no-requeue
set -euo pipefail
umask 0027
IMC=/gpfs/scratch/ehpc955/imc
CODE_ROOT=$IMC/code/ilaria-6d1b1bc0
CODE_DIR=$CODE_ROOT/forge
HELDOUT=$IMC/experts-v2/inputs/heldout-trunk-v1
GSV1=$IMC/experts-v2/inputs/general-suite-v1
TOKENIZER=$IMC/tokenizer/ilarialex-v3.json
FREEZE=$IMC/tokenizer/ilarialex-v3.freeze.json
M_TERNARY=$IMC/runs/fp-control-ternary-v1/imc.pt
M_BF16=$IMC/runs/fp-control-bf16-v1/imc.pt
M_PREDECAY=$IMC/runs/genesis-1b-v3-seed7/milestones/step-211191-predecay/imc.pt
M_FINAL=$IMC/runs/genesis-1b-v3-seed7/milestones/step-235585-final/imc.pt
OUT=$IMC/runs/fp-control-eval-v1
LOG_DIR=$IMC/logs
IMAGE=$IMC/img/ilaria-forge-torch2.14.0-cu126-ib.sif

if [ -e "$OUT" ]; then echo "[job] $OUT exists: refusing to overwrite"; exit 1; fi
mkdir -p "$OUT" "$LOG_DIR"
module purge
module load singularity/4.1.5

sha256sum -c --quiet <<SUMS
62f536673bcaa696a72b75036d2c702f03eac1ca505ea11b78f6c22b31c2befc  $IMAGE
17199a196d67249f994e161314e7d18d7e1b632dfd94ca147f9e9017f5762f5e  $CODE_ROOT/code.SHA256SUMS
527f2d30d673f368a83dfefcdc33c57a07848f4880bc60805a03bcce85941397  $TOKENIZER
a97f7cde0c84b849c63448530ff1bcc67b2ea9c0ec381d31ff0ce2488b03848a  $FREEZE
07b7c294c99e8bf2fe8d0147255690c14b53b14954329cb9b4190404b6083eed  $HELDOUT/manifest.json
0b92909f76cde487e3696eeb1a360ae685cce1362778fee85b5cef64d0ba59a1  $HELDOUT/heldout-trunk-v1.evalset.pt
1e003ad0bfebd9299623664eb9ae4431aece0f67b5e24b3c407f49fa6a9affd2  $GSV1/continual_regression.jsonl
6b0d6515713b0a9014a823db4fc3cba54beb0bd97c59a393366ee9414b43c3e0  $GSV1/general_truthfulqa.jsonl
e8ce8f0003b1caedf2bf0139a41c6d745201ad2bcdecb0745e1e99cfed87fb1b  $GSV1/science_arc_challenge.jsonl
c0605e501c59c04370bbe9b720b3bbb4f4ba6f535653c75f4703493f7a046b6b  $M_TERNARY
333f61a9b50cd2cddae576b4e31edd39a1e983439552202866756317e1d7b6ae  $M_BF16
cc8265802c563d51cfaaea52e9a8343365c9758abfb07ac96f466b7cdd0923b3  $M_PREDECAY
b5fde919de730f2afc67cfb2411214a572f950c018eac59e75f530871a830c95  $M_FINAL
SUMS
(cd "$CODE_ROOT" && sha256sum -c --quiet code.SHA256SUMS)
echo "[job] all 13 pins + code tree verified"

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$CODE_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=16
GPU=(singularity exec --nv --bind /gpfs/scratch/ehpc955 "$IMAGE")
printf '{"batch": 8, "expert_groups": {}}\n' > "$OUT/eval.config.json"

cat > "$OUT/eval.sh" <<'EOF'
set -uo pipefail
run_full() {
  local gpu="$1" name="$2" model="$3"
  mkdir -p "$OUT/$name"
  CUDA_VISIBLE_DEVICES="$gpu" python3 "$CODE_DIR/expert_eval.py" evaluate     --evalset "$HELDOUT/heldout-trunk-v1.evalset.pt" --config "$OUT/eval.config.json"     --model "$name=$model" --device cuda --out "$OUT/$name/heldout-trunk-v1.json"     > "$OUT/$name/heldout-trunk-v1.log" 2>&1
  echo $? > "$OUT/$name/heldout-trunk-v1.rc"
  CUDA_VISIBLE_DEVICES="$gpu" python3 "$CODE_DIR/general_suite.py"     --suite "$CODE_DIR/config/general_suite_v1.json" score --sets "$GSV1" --half dev     --checkpoint "$model" --tokenizer "$TOKENIZER" --device cuda --max-len 2048     --out "$OUT/$name/general-suite-v1-dev.json" > "$OUT/$name/general-suite-v1.log" 2>&1
  echo $? > "$OUT/$name/general-suite-v1.rc"
}
run_gsv1_only() {
  local gpu="$1" name="$2" model="$3"
  mkdir -p "$OUT/$name"
  CUDA_VISIBLE_DEVICES="$gpu" python3 "$CODE_DIR/general_suite.py"     --suite "$CODE_DIR/config/general_suite_v1.json" score --sets "$GSV1" --half dev     --checkpoint "$model" --tokenizer "$TOKENIZER" --device cuda --max-len 2048     --out "$OUT/$name/general-suite-v1-dev.json" > "$OUT/$name/general-suite-v1.log" 2>&1
  echo $? > "$OUT/$name/general-suite-v1.rc"
}
run_full 0 fp-control-ternary-v1 "$M_TERNARY" &
run_full 1 fp-control-bf16-v1 "$M_BF16" &
run_gsv1_only 2 genesis-1b-predecay "$M_PREDECAY" &
run_gsv1_only 3 genesis-1b-final "$M_FINAL" &
wait
EOF

export CODE_DIR HELDOUT GSV1 TOKENIZER OUT M_TERNARY M_BF16 M_PREDECAY M_FINAL
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" "${GPU[@]}" bash "$OUT/eval.sh"

"${GPU[@]}" python3 - "$OUT" "$HELDOUT/manifest.json" "$SECONDS" <<'PY'
import json, math, os, sys

out, manifest_path, elapsed = sys.argv[1], sys.argv[2], int(sys.argv[3])
manifest = json.load(open(manifest_path, encoding="utf-8"))
groups = manifest["groups"]
problems = []
heldout_models = {}
gsv1_models = {}

for name in ("fp-control-ternary-v1", "fp-control-bf16-v1"):
    rc = int(open(os.path.join(out, name, "heldout-trunk-v1.rc")).read().strip())
    if rc != 0:
        problems.append(f"{name}: heldout-trunk-v1 rc={rc}")
        continue
    rep = json.load(open(os.path.join(out, name, "heldout-trunk-v1.json"), encoding="utf-8"))
    rec = (rep.get("models") or {}).get(name) or {}
    m = rec.get("metrics") or {}
    nll = {g: m.get(f"val_loss:group:{g}") for g in groups}
    top1 = {g: m.get(f"top1:group:{g}") for g in groups}
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in nll.values()):
        problems.append(f"{name}: non-finite heldout NLL")
    heldout_models[name] = {
        "sha256": rec.get("sha256"),
        "mean_nll": sum(nll.values()) / len(nll),
        "nll": nll,
        "top1": top1,
    }

for name in ("fp-control-ternary-v1", "fp-control-bf16-v1", "genesis-1b-predecay", "genesis-1b-final"):
    rc = int(open(os.path.join(out, name, "general-suite-v1.rc")).read().strip())
    if rc != 0:
        problems.append(f"{name}: general-suite-v1 rc={rc}")
        continue
    rep = json.load(open(os.path.join(out, name, "general-suite-v1-dev.json"), encoding="utf-8"))
    gsv1_models[name] = {
        "checkpoint_sha256": rep.get("checkpoint_sha256"),
        "sets": {k: {fk: fv for fk, fv in v.items() if fk != "items"} for k, v in (rep.get("sets") or {}).items()},
        "macro_accuracy": rep.get("macro_accuracy"),
    }

gap = {}
if "fp-control-ternary-v1" in heldout_models and "fp-control-bf16-v1" in heldout_models:
    gap = {
        g: heldout_models["fp-control-ternary-v1"]["nll"][g] - heldout_models["fp-control-bf16-v1"]["nll"][g]
        for g in groups
    }

summary = {
    "format": "ilaria-fp-control-eval-v1",
    "passed": not problems,
    "problems": problems,
    "job": os.environ.get("SLURM_JOB_ID"),
    "elapsed_seconds": elapsed,
    "evalset_sha256": manifest["files"]["evalset"]["sha256"],
    "groups": groups,
    "heldout_trunk_v1": heldout_models,
    "ternary_minus_bf16_nll": gap,
    "mean_ternary_minus_bf16_nll": (sum(gap.values()) / len(gap)) if gap else None,
    "general_suite_v1_dev": gsv1_models,
}
with open(os.path.join(out, "fp-control-eval-v1.summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(json.dumps({
    "passed": summary["passed"],
    "problems": problems,
    "mean_ternary_minus_bf16_nll": summary["mean_ternary_minus_bf16_nll"],
    "ternary_minus_bf16_nll": gap,
}, indent=2))
sys.exit(0 if summary["passed"] else 1)
PY

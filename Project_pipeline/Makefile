PY=python

# Defaults (override on command line)
SAVE?=runs/tmp
NFE?=20
SEED?=0
DDPM_CKPT?=runs/ddpm_full/last.pt
TRIAD_CKPT?=runs/triad_full/last.pt
N?=10000
NFES?=10 20 35
OUT?=results/results_full.csv
ROWS?=8
COLS?=8
VIZ_OUT?=figs/compare_panel.png
DEVICE?=mps
K?=30
LAM?=1.0
OUTDIR?=figs/inpaint

.PHONY: train_ddpm train_triad fid viz inpaint twofield

train_ddpm:
	$(PY) train_ddpm.py --save_dir $(SAVE) --seed $(SEED)

train_triad:
	$(PY) train_triad_flow.py --save_dir $(SAVE) --nfe $(NFE) --seed $(SEED)

fid:
	$(PY) compare_fid_tinyaware.py \
	--ddpm_ckpt $(DDPM_CKPT) \
	--triad_ckpt $(TRIAD_CKPT) \
	--n $(N) --nfe_list $(NFES) --csv $(OUT)

viz:
	$(PY) viz_compare.py \
	--ddpm_ckpt $(DDPM_CKPT) \
	--triad_ckpt $(TRIAD_CKPT) \
	--nfe $(NFE) --rows $(ROWS) --cols $(COLS) --out $(VIZ_OUT)

inpaint:
	$(PY) run_cifar_inpaint_daps.py \
	--device $(DEVICE) \
	--triad_ckpt $(TRIAD_CKPT) \
	--ddpm_ckpt $(DDPM_CKPT) \
	--nfe $(NFE) --K $(K) --lam $(LAM) --out $(OUTDIR)

twofield:
	$(PY) experiments/run_C_wave_FIXED.py

PY=python

.PHONY: grids
grids:
	$(PY) make_grids_verbose.py \
	  --ddpm_ckpt runs/ddpm_full/last.pt \
	  --triad_ckpt runs/triad_full/last.pt \
	  --n 64 --ddpm_steps 500 --nfe_list 10 20 --outdir figs

# --- DAPS toy inpainting (fast local smoke) ---
PY=python
DEVICE ?= mps
BATCH ?= 16        # number of images (script uses --batch)
K ?= 12            # DAPS outer iters
LAM ?= 1.0         # data fidelity weight
DDPM_STEPS ?= 50   # short DDPM refresh
NFE ?= 15          # Triad NFEs
HOLE ?= 12         # central box size (pixels) for the mask
OUTDIR ?= figs/inpaint

.PHONY: daps_toy
daps_toy:
	$(PY) run_cifar_inpaint_daps.py \
	  --device $(DEVICE) \
	  --ddpm_ckpt runs/ddpm_full/last.pt \
	  --triad_ckpt runs/triad_full/last.pt \
	  --K $(K) --lam $(LAM) \
	  --ddpm_steps $(DDPM_STEPS) --nfe $(NFE) \
	  --batch $(BATCH) --hole $(HOLE) \
	  --out $(OUTDIR)

.PHONY: cluster_setup cluster_train cluster_fid cluster_daps
cluster_setup:
	sbatch scripts/setup_env.sh
cluster_train:
	sbatch scripts/train_full.sh
cluster_fid:
	sbatch scripts/fid_curves.sh
cluster_daps:
	sbatch scripts/daps_inpaint.sh

#! /bin/bash 
#
#SBATCH --output=/cluster/work/refregier/alexree/multiprobe_desi_act_isw/esub_logs/train_emu_cmb_ee_mgcamb_main_index%a.o 
#SBATCH --error=/cluster/work/refregier/alexree/multiprobe_desi_act_isw/esub_logs/train_emu_cmb_ee_mgcamb_main_index%a.e 
#SBATCH --job-name=train_emu_cmb_ee_mgcamb_main 
#SBATCH --array=1-1 
#SBATCH --time=8:00:00 
#SBATCH --mem-per-cpu=8192 
#SBATCH --tmp=2000 
#SBATCH --cpus-per-task=60 
#SBATCH --gpus=1 
#SBATCH --gres=gpumem:20g 

srun --gpus=1 --gres=gpumem:20g bash;  python -m esub.submit --job_name=train_emu_cmb_ee_mgcamb --tasks='0 > 1' --source_file=source_esub.sh --main_memory=8192.0 --main_time=8.0 --main_scratch=2000 --function=main --executable=/cluster/work/refregier/alexree/multiprobe_desi_act_isw/scripts/train_emulator.py --n_jobs=1 --log_dir=/cluster/work/refregier/alexree/multiprobe_desi_act_isw/esub_logs --system=slurm --main_name=main --batchsize=100000 --max_njobs=-1 --main_n_cores=60 --main_gpu=1 --main_gpu_memory=20000 --esub_verbosity=3 --main_mode=jobarray --mode=jobarray --model_name=ee_mgcamb --training_data_file=/cluster/scratch/areeves/mgcamb_cmb_td_filtered/total_data.h5 --cmb_component=ee --cmb_ell_min=2 --max_output_abs=1e10 --epochs=1000 --log_preprocess --pca_preprocess --npca=512 --ntrain=1000000 --verbosity=debug 
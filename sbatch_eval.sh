ADD_SLURM_ARGS=""
BATCH_SIZE=0
GPU=0
GPU_TYPE="gpu"
CHECKPOINT_FILE=""
FRAMEWORK=0
CPUS=16
CONFIG_NAME=resnet18
DATA_CFG_NAME=""
EXPERIMENT_PATH=""
EXCLUDE_TASK=""
CHECKPOINT_NAME="best_model"
DEBUG=0
EVAL=0
JOBNAME=""
HYDRA_CMDS=""
# K is not default set to 1, as some datasets might not support K-fold cross-validation (s.a. BraTS) 
K=""
MEMORY=32GB
NO_SLURM=0
NODE=""
NTASKS=1
NWORKERS=0
OVERFIT_TO_N=""
PARTITION=universe
QOS=""
SLIDING_WINDOW=0
SLURM_TIME="2-12:00"

Help()
{
    echo "options:"


    echo -e "-b <BATCH_SIZE> \t Batch size to be used during evaluation"
    echo -e "-c <CPUS_PER_TASK>\t SLURM job number of CPUs per task [Default: $CPUS]" 
    echo -e "-C <CHECKPOINT_NAME> \t Name of checkpoint (e.g. best_model) [Default: $CHECKPOINT_NAME]" 
    echo -e "-d <DATA_CFG_NAME> \t If provided will use this cfg file to load dataset"
    echo -e "-D \t\t\t Activate DEBUG mode, no directory is created and no SLURM job scheduled" 
    echo -e "-e <EXCLUDE_TASK> \t Task that should be left out during evaluation (i.e. LOO eval). Use 'ALL' to do a run for every input_task."
    echo -e "-g <N_GPUS>\t\t if set uses GPU (Default: $GPU)"
    echo -e "-G <GPUS_TYPE>\t\t it sets the kind of GPU to use (Default: $GPU, uses whatever is available)"
    echo -e "-h\t\t\t show help" 
    echo -e "-j <JOBNAME>\t\t Specify SLURM JOBNAME [Default: <JOB_NAME>_training]" 
    echo -e "-m <MEMORY>\t\t [Default: $MEMORY]"
    echo -e "-n <CONFIG_NAME>\t specify which hydra config to run. [Default: $CONFIG_NAME]"  
    echo -e "-N <NUM_WORKERS> \t Number of workers to be used. [Default: $NWORKERS]"
    echo -e "-p <EXPERIMENT_PATH> \t Path to experiment"
    echo -e "-P <PARTITION>\t\t SLURM partition [Default: $PARTITION]"
    echo -e "-q <QOS>\t\t Select QOS" 
    echo -e "-s \t\t\t Evaluate with sliding window activated"
    echo -e "-S <SLURM_ARGS>\t\t Add additional SLURM arguments"
    echo -e "-T <TIME>\t\t SLURM time [Default: $SLURM_TIME]"
    echo -e "-t <NTASKS>\t\t NTASKS run in SLURM [Default: $NTASKS]"
    echo -e "-X <NODE>\t\t SLURM node [Default: $NODE]"
    echo 
}

while getopts 'b:c:C:d:De:Eg:G:hj:m:N:n:p:P:q:sS:T:t:X:' opt; do 
    case "$opt" in
        b)
            BATCH_SIZE="$OPTARG"
            ;;
        c)
            CPUS="$OPTARG"
            ;;
        C)
            CHECKPOINT_NAME="$OPTARG"
            ;;
        d)
            DATA_CFG_NAME="$OPTARG"
            ;;
        D)
            DEBUG=1
            ;;
        e)
            EXCLUDE_TASK="$OPTARG"
            ;;
        # F)
        #     FRAMEWORK=1
        #     ;; 
        g) 
            GPU="$OPTARG"
            ;; 
        G)  
            GPU_TYPE="$GPU_TYPE:$OPTARG"
            ;;
        # H) 
        #     HYDRA_CMDS="$OPTARG"
        #     ;;
        h) 
            Help
            exit
            ;;
        j)  
            JOBNAME="$OPTARG"
            ;;
        # k) 
        #     K="$OPTARG"
        #     ;; 
        m)
            MEMORY="$OPTARG"
            ;; 
        N)
            NWORKERS="$OPTARG"
            ;;
        n) 
            CONFIG_NAME="$OPTARG"
            ;;
        # o)  
        #     OVERFIT_TO_N="$OPTARG"
        #     ;;
        p) 
            EXPERIMENT_PATH="$OPTARG"
            ;;
        P)
            PARTITION="$OPTARG"
            ;;
        q)
            QOS="$OPTARG"
            ;;
        s)
            SLIDING_WINDOW=1
            ;;
        S)
            ADD_SLURM_ARGS="$OPTARG"
            ;;
        T)
            SLURM_TIME="$OPTARG"
            ;;
        t)  
            NTASKS="$OPTARG"
            ;;
        X)
            NODE="$OPTARG"
            ;;
        ?) 
            echo "Invalid option!" 
            Help
            exit
            ;;
    esac
done

# =============================================================================
# SLURM output setup: 

# MONTH_DAY_YEAR
DATE=$(date +"%Y-%m-%d")
# HOUR_MINUTE_SECOND_MILLISECONDS
TIME=$(date +"%H-%M-%S-%6N")

# OUTPUT_DIR="outputs/train/$CONFIG_NAME/$DATE/$TIME"
OUTPUT_DIR="outputs/slurm"
# OUTPUT_FILE="slurm.out"

# =============================================================================
# SLURM jobname setup: 

# if no jobname was specified, default to generic name: 
if [ -z "$JOBNAME" ]; then
    JOBNAME="eval"
fi

# =============================================================================
# Constructing SLURM arguments
SLURM_ARGS="--partition=$PARTITION"  # Select node partition
SLURM_ARGS="$SLURM_ARGS --job-name=$JOBNAME"  # Set SLURM job name
SLURM_ARGS="$SLURM_ARGS --mem=$MEMORY"  # Set amount of memory to reserve
SLURM_ARGS="$SLURM_ARGS --cpus-per-task=$CPUS"  # Number of cpu cores
if [ $(($GPU)) -gt 0 ]; then
    SLURM_ARGS="$SLURM_ARGS --gres=$GPU_TYPE:$GPU"  # Add gpu support to SLURM job
fi
SLURM_ARGS="$SLURM_ARGS --ntasks-per-node=$NTASKS"
# SLURM_ARGS="$SLURM_ARGS --output=${OUTPUT_DIR}/${OUTPUT_FILE}"  # Add output file 
SLURM_ARGS="$SLURM_ARGS --output=${OUTPUT_DIR}/${DATE}/slurm-%j.out"  # Add output file 
SLURM_ARGS="$SLURM_ARGS --time=${SLURM_TIME}"  # Set time limit for SLURM job
if [ -n "$NODE" ]; then 
    SLURM_ARGS="$SLURM_ARGS --nodelist=$NODE"
fi
# QOS: 
if [ -n "$QOS" ]; then
    SLURM_ARGS="$SLURM_ARGS --qos=$QOS"
fi
# Add additional SLURM arguments
if [ -n "$ADD_SLURM_ARGS" ]; then 
    SLURM_ARGS="$SLURM_ARGS $ADD_SLURM_ARGS"
fi

# =============================================================================
# Constructing EVAL arguments 
EVAL_ARGS="--name=$EXPERIMENT_PATH --checkpoint=$CHECKPOINT_NAME --gpus=$GPU --num-workers=$NWORKERS"

if [ -n "$DATA_CFG_NAME" ]; then 
    EVAL_ARGS="$EVAL_ARGS --data-cfg=$DATA_CFG_NAME"
fi 

if [ $(($BATCH_SIZE)) -gt 0 ]; then
    EVAL_ARGS="$EVAL_ARGS --batchsize=$BATCH_SIZE"
fi

if [ -n "$EXCLUDE_TASK" ]; then 
    EVAL_ARGS="$EVAL_ARGS --exclude=$EXCLUDE_TASK"
fi 

if [ $(($SLIDING_WINDOW)) -gt 0 ]; then
    EVAL_ARGS="$EVAL_ARGS --sliding-window"
fi

# =============================================================================
# Printing all important settings
echo "- SLURM ARGUMENTS:"
echo "$SLURM_ARGS" 
echo "- EVAL ARGUMENTS:"
echo $EVAL_ARGS

# =============================================================================
# End shell script execution if in DEBUG mode 
if [ $DEBUG -eq 1 ]; then 
    exit
fi 

# =============================================================================
# run SLURM job! 
WRAP=""
if [ $(($GPU)) -gt 0 ]; then
    WRAP="$WRAP nvidia-smi;"
fi 
# WRAP="$WRAP WANDB__SERVICE_WAIT=300 CUDA_LAUNCH_BLOCKING=1 TORCH_USE_CUDA_DSA=1"
WRAP="$WRAP WANDB__SERVICE_WAIT=300;"

WRAP="$WRAP python eval.py"
WRAP="$WRAP $EVAL_ARGS"

sbatch $SLURM_ARGS --wrap="$WRAP" # >> $OUTPUT_DIR/$OUTPUT_FILE

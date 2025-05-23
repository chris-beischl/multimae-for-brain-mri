ADD_SLURM_ARGS=""
GPU=0
GPU_TYPE="gpu"
CHECKPOINT_FILE=""
FRAMEWORK=0
CPUS=16
CONFIG_NAME=resnet18
DEBUG=0
EVAL=0
JOBNAME=""
HYDRA_CMDS=""
# K is not default set to 1, as some datasets might not support K-fold cross-validation (s.a. BraTS) 
K=""
MEMORY=32GB
NO_SLURM=0
NTASKS=1
OVERFIT_TO_N=""
PARTITION=universe
NODE=""
QOS=""
SLURM_TIME="2-12:00"

Help()
{
    echo "options:"
    echo -e "-c <CPUS_PER_TASK>\t SLURM job number of CPUs per task [Default: $CPUS]" 
    echo -e "-D \t\t\t Activate DEBUG mode, no directory is created and no SLURM job scheduled" 
    # echo -e "-F \t\t\t Config file uses Framework (e.g. SimCLR)" 
    echo -e "-E \t\t\t Activate evaluation mode, only run eval, no train. Hydra commands parsed with -H are used as eval commands."
    echo -e "-g <N_GPUS>\t\t if set uses GPU (Default: $GPU)"
    echo -e "-G <GPUS_TyPE>\t\t it sets the kind of GPU to use (Default: $GPU, uses whatever is available)"
    echo -e "-H <HYDRA_CMDS>\t\t add hydra commands, if multiple, write them all together in \"first.command, second.command, ...\"!" 
    echo -e "-h\t\t\t show help" 
    echo -e "-j <JOBNAME>\t\t Specify SLURM JOBNAME [Default: <JOB_NAME>_training]" 
    # echo -e "-k <K>\t\t\t For K-fold cross-validation. If not set, defaults to config setting"
    echo -e "-m <MEMORY>\t\t [Default: $MEMORY]"
    # echo -e "-N\t\t\t Run script without SLURM"
    echo -e "-n <CONFIG_NAME>\t specify which hydra config to run. [Default: $CONFIG_NAME]"  
    # echo -e "-o <N_OVERFIT>\t\t overfit to <N_OVERFIT> samples"
    echo -e "-P <PARTITION>\t\t SLURM partition [Default: $PARTITION]"
    echo -e "-q <QOS>\t\t\t" 
    echo -e "-S <SLURM_ARGS>\t\t Add additional SLURM arguments"
    echo -e "-T <TIME>\t\t SLURM time [Default: $SLURM_TIME]"
    echo -e "-t <NTASKS>\t\t NTASKS run in SLURM [Default: $NTASKS]"
    echo -e "-X <NODE>\t\t SLURM node [Default: $NODE]"
    echo 
}

while getopts 'c:DEg:G:H:hj:m:Nn:P:q:S:T:t:X:' opt; do 
    case "$opt" in
        c)
            CPUS="$OPTARG"
            ;;
        D)
            DEBUG=1
            ;;
        E)
            EVAL=1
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
        H) 
            HYDRA_CMDS="$OPTARG"
            ;;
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
        # N)
        #     NO_SLURM=1
        #     ;;
        n) 
            CONFIG_NAME="$OPTARG"
            ;;
        # o)  
        #     OVERFIT_TO_N="$OPTARG"
        #     ;;
        P)
            PARTITION="$OPTARG"
            ;;
        q)
            QOS="$OPTARG"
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

# create output directory if not exist AND not in DEBUG mode 
# if [ $DEBUG -eq 0 ]; then
#     mkdir -p $OUTPUT_DIR
# fi

# =============================================================================
# Checkpoint directory setup [DEPRICATED]

# Checkpoint directory is constructed directly by HYDRA from config name, 
# defined in configs/callbacks/model_cheeckpoint.yaml. 
# Checkpoint filename is constructed in src/train.py since it requires the 
# wandb run_id. 
# CHECKPOINT_DIR="checkpoints/${CONFIG_NAME}/"

# =============================================================================
# SLURM jobname setup: 

# if no jobname was specified, default to generic name: 
if [ -z "$JOBNAME" ]; then
    JOBNAME="${CONFIG_NAME}"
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
# Constructing HYDRA arguments 
HYDRA_ARGS="--config-name=$CONFIG_NAME" 
# if checkpointfile was specified:
# if [ -n "$CHECKPOINT_ARG" ]; then 
#     HYDRA_ARGS="$HYDRA_ARGS ++checkpoint=$CHECKPOINT_FILE"
# fi 
# HYDRA_ARGS="$HYDRA_ARGS hydra.run.dir=$OUTPUT_DIR"
# if [ -n "$K" ]; then 
#     HYDRA_ARGS="$HYDRA_ARGS ++data.k=$K"
# fi
# # For overfitting
# if [ -n "$OVERFIT_TO_N" ]; then
#     HYDRA_ARGS="$HYDRA_ARGS ++data.overfit_to_n=$OVERFIT_TO_N"
# fi 
# Add additional hydra commands 
if [ -n "$HYDRA_CMDS" ]; then 
    HYDRA_ARGS="$HYDRA_ARGS $HYDRA_CMDS"
fi 

# =============================================================================
# Printing all important settings
echo "- SLURM ARGUMENTS:"
echo "$SLURM_ARGS" 
echo "- HYDRA ARGUMENTS:"
echo $HYDRA_ARGS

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
# if [ $FRAMEWORK -eq 1 ]; then
#     WRAP="$WRAP python train.py"
# else 

if [ $EVAL -eq 1 ]; then 
    WRAP="$WRAP python test.py"
else
    WRAP="$WRAP python train.py"
fi
# fi
WRAP="$WRAP $HYDRA_ARGS"

# if [ $NO_SLURM -eq 1 ]; then 
#     echo "Running without SLURM"
#     echo $WRAP
# #     echo $OUTPUT_DIR/$OUTPUT_FILE
#     $( $WRAP ) 
# else 
sbatch $SLURM_ARGS --wrap="$WRAP" # >> $OUTPUT_DIR/$OUTPUT_FILE
# fi
# sbatch $SLURM_ARGS --wrap="$WRAP" 
# hydra.run.dir=$OUTPUT_DIR to pipe hydra output to the same subdirectory as slurm
# sbatch --partition=$PARTITION --job-name=$JOBNAME --mem=$MEMORY --cpus-per-task=$CPUS $GPU --ntasks=$NTASKS --output="${OUTPUT_DIR}/${OUTPUT_FILE}" --wrap="python src/train.py --config-name=${CONFIG_NAME} hydra.run.dir=$OUTPUT_DIR ++callbacks.model_checkpoint.dirpath=${CHECKPOINT_DIR} ${HYDRA_CMDS}"
# sbatch $SLURM_ARGS --wrap="python src/train.py --config-name=${CONFIG_NAME} ${CHECKPOINT_ARG} hydra.run.dir=$OUTPUT_DIR ${HYDRA_CMDS}"

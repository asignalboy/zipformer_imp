export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29500
export NNODES=1
export NPROC_PER_NODE=1

torchrun \
  --nnodes=$NNODES \
  --node_rank=0 \
  --nproc_per_node=$NPROC_PER_NODE \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  trainer.py
model_name=llama3.1-8b
DATASET="gsm"
export CUDA_VISIBLE_DEVICES=0
python -B test.py -m $model_name -d $DATASET --kv_type evict --ratio 0.3

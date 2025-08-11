unset HF_ENDPOINT
datasets=(gsm)
models=(llama3.1-8b)
export CUDA_VISIBLE_DEVICES=0
for model in ${models[@]}; do
    for dataset in ${datasets[@]}; do
        python -B eval.py -m $model -d $dataset --kv_type retain --num 128
    done
done

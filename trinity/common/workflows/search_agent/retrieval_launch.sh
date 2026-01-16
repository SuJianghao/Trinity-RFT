# bash trinity/common/workflows/search_agent/retrieval_launch.sh
export PYTHONPATH=/home/sujianghao.sjh/general:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=7
export WHALE_API_KEY=MU9VBW6454

file_path=/data/oss_bucket_0/quxian/data/qa_benchmark
index_file=$file_path/e5-idx/e5_Flat.index
corpus_file=$file_path/wiki-corpus/wiki-18.jsonl
retriever_name=e5
model_name=e5-base-v2_quxian1


python trinity/common/workflows/search_agent/tools/retrieval_server.py --index_path $index_file \
                                            --corpus_path $corpus_file \
                                            --model_name $model_name \
                                            --topk 3 \
                                            --faiss_gpu
                                            #--retriever_name $retriever_name \
                                            
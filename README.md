# Pashto Mini-GPT
 
Small GPT trained on Pashto text, built along Karpathy's "Let's build GPT" + tokenizer videos,
evaluated with NLP-course ideas (n-gram baselines, perplexity, tokenization, edit distance).
 
## Run order
```bash
pip install -r requirements.txt
python get_data.py                         # Pashto Wikipedia -> data/raw/ (add your own .txt there too)
python data_prep.py                        # clean + split -> data/train.txt, data/val.txt
 
python tok.py --kind char --out tokenizers/char.json
python tok.py --kind bpe --vocab_size 4000 --out tokenizers/bpe.json
 
python ngram.py --tokenizer tokenizers/char.json --orders 1 2 3 4 5 6    # baseline
python ngram.py --tokenizer tokenizers/bpe.json  --orders 1 2 3
 
python train.py --tokenizer tokenizers/char.json --out_dir out/char      # GPU (Colab/Kaggle)
python train.py --tokenizer tokenizers/bpe.json  --out_dir out/bpe
python evaluate.py out/char out/bpe                                      # compare bits/char
 
python app.py out/bpe                                                    # demo
```
 
## Dialect experiment (links to Assignment 1)
```bash
python data_prep.py --raw dialects/yusufzai.txt --out data/dialects/yusufzai --min_len 5
python data_prep.py --raw dialects/kandahari.txt --out data/dialects/kandahari --min_len 5
python train.py --init_from out/bpe --data_dir data/dialects/yusufzai --out_dir out/bpe_yusufzai --max_iters 1000 --lr 1e-4
python dialect_distance.py out/bpe_yusufzai --ref yusufzai=data/dialects/yusufzai/train.txt --ref kandahari=data/dialects/kandahari/train.txt
```
 
## Notes
- Compare models by **bits per character** only; perplexity differs by token unit.
- If val loss rises while train loss falls, you're overfitting: more data, more dropout, smaller model.
- No GPU? `--preset tiny` runs on CPU for sanity checks.
 

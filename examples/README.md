# Example: PubMed abstracts → ontology

`pubmed_chains.tsv` is a ready-made input for the pipeline: 10,666 coreference chains that
[fastcoref](https://github.com/shon-otmazgin/fastcoref) produced from 2,975 PubMed abstracts on
diabetes, hypertension, cancer and asthma treatment. `pmids.txt` lists the source abstracts.

## Run the pipeline on the bundled chains

From the repository root, with the main requirements installed:

```
python create_clean_nodes.py --file_path examples/pubmed_chains.tsv
```

Then run `Ontology Building.ipynb` with `data_path = "./data"`. On a laptop the whole run takes
under a minute.

## Build chains from your own documents

fastcoref needs an older `transformers` than this repository, so install it in a separate environment:

```
python -m venv fcoref-venv
source fcoref-venv/bin/activate
pip install fastcoref "transformers==4.40.2" "datasets==2.19.1"
python -m spacy download en_core_web_sm
```

1. Get documents. `fetch_pubmed.py` downloads abstracts for any PubMed query, or re-fetches the bundled sample:
   ```
   python examples/fetch_pubmed.py --pmids examples/pmids.txt --out abstracts.json
   ```
2. Run coreference resolution. The input is the JSON from step 1, or a `.txt` file with one document per line:
   ```
   python examples/run_fcoref.py --input abstracts.json --out chains.tsv
   ```
3. Switch back to the main environment and continue with `create_clean_nodes.py --file_path chains.tsv`.

The chains file has one chain per line, with mentions separated by TAB.

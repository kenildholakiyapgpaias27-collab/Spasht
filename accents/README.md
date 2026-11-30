# Accent reference clips

Each `*.wav` here is a ~12–18 s clip of a real speaker, used by Spasht to copy that accent.
They come from **EDACC, the Edinburgh International Accents of English Corpus**
(https://huggingface.co/datasets/edinburghcstr/edacc), licensed **CC BY-SA 4.0**.
Speaker IDs and source lines for every clip are in `bank.json`.

These clips are shared under the same CC BY-SA 4.0 licence. Rebuild them with:

    .venv/bin/python -m eval.fetch_accent_bank

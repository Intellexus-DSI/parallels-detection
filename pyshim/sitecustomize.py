"""Work around an incompatible torch / triton pair in a shared environment.

With torch < 2.7 and triton >= 3.5 installed side by side (the eimtest server's torch_env:
torch 2.6.0, triton 3.6.0) any Hugging Face model load crashes inside torch._inductor
(AttrsDescriptor ImportError). Nothing here uses triton, so it is hidden from Python.

run_pipeline.py and scripts/corpus_run/run_corpus.sh put this folder on PYTHONPATH for every child
process; Python imports sitecustomize at start-up. In a matching environment it does
nothing. Versions are read from package metadata, so torch is not imported here.

It also turns torch.compile off (TORCHDYNAMO_DISABLE=1, unless set): with triton present the
encoder's embeddings get compiled, which needs a C compiler and the Python headers (a uv
venv on the system Python 3.10 of eimtest has none, so the embedding stage crashed).
Production never compiled (triton was hidden), so this changes no output.
"""
import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")


def _hide_incompatible_triton():
    import sys
    from importlib.metadata import PackageNotFoundError, version

    def major_minor(pkg):
        return tuple(int(x) for x in version(pkg).split("+")[0].split(".")[:2])

    try:
        if major_minor("torch") < (2, 7) and major_minor("triton") >= (3, 5):
            sys.modules["triton"] = None
    except (PackageNotFoundError, ValueError):
        pass


_hide_incompatible_triton()

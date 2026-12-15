# SoupFold: one model, one checkpoint

[SoupFold](https://github.com/hsjang0/soupfold) as a single model: OpenDDE as the anchor, ESMFold2 and Protenix as peers. One
install, one checkpoint, one command. For the method and the full pipeline, see the [main branch](https://github.com/hsjang0/soupfold).

## Run

```bash
git clone -b soup-opendde-pack https://github.com/hsjang0/soupfold.git && cd soupfold
uv venv --python 3.12 && uv pip install -e .
.venv/bin/soupfold-pack --input examples/9mnb/9mnb.json
```

The first run downloads the [checkpoint](https://huggingface.co/hyosoon0/soup-opendde-pack) (18 GB) and the CCD data (0.7 GB) from
Hugging Face. Samples go to `soupfold_out/samples/soupfold/opendde/seed_1/`: `<system>__s<i>.cif` and `<system>__conf.json`.

The input is a Protenix-format JSON, as in the [main branch](https://github.com/hsjang0/soupfold#input). Template structures are read
from `mmcif/` next to it.

If a chain has one a3m (no separate paired file) with taxonomy in its headers (`key=<id>`, `TaxID=<id>` or `UniRef100_<acc>_<id>`),
ESMFold2 pairs by that taxonomy.

| option | |
|---|---|
| `--seeds 1-5` | seeds to run, default 1 |
| `--workdir <dir>` | output directory, default `soupfold_out` |
| `--chunk-thresholds '{"1024":64,"2048":16}'` | OpenDDE trunk chunk sizes by token count; the default fits an 80 GB GPU, smaller chunks use less memory |
| `--checkpoint`, `--protenix-root`, `--template-mmcif-dir` | use local files instead of the defaults |

## Performance

![Mean DockQ and success rates on CoFold Arena, SoupFold and the leaderboard models](assets/cofold_arena.png)

The 422 antibody-antigen targets of [CoFold Arena](https://cofoldarena.ai/). Other models show the official leaderboard scores with
MSA (site data of 2026-10-29). SoupFold is our own run of this branch, following the official setting.

## License

The [MIT License](LICENSE) covers our original SoupFold contributions. You may use this OpenDDE, ESMFold2
and Protenix configuration commercially under the terms of the components it uses. It uses no AlphaFold3 components.

The bundled model code retains its upstream licenses. See the [model code notices](soupfold/models/NOTICE.md)
and [license texts](LICENSES). For the weights, see the [checkpoint notice](https://huggingface.co/hyosoon0/soup-opendde-pack/blob/main/NOTICE.md)
and the [model terms in the main README](https://github.com/hsjang0/soupfold/blob/main/README.md#license),
including the [Biohub Acceptable Use Policy](https://biohub.org/acceptable-use-policy/) referenced by the ESM model cards.

To cite SoupFold, see the [main branch](https://github.com/hsjang0/soupfold#citation).

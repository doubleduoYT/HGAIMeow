# V13 corpus: data release for the 105M track (2027-01-01)

**Run:** corpus_release.yml, run 53118185074 (config: CORPUS_RELEASE.json).
**Inputs:** the pack is the artifact of run 52955853575; the base is the V12 archive release
`ckpt-archive-pi-ml-data-v12-49777148926`, whose SHA256SUMS was checked.

**Result: ALL OK.**
- **Stored:** the Actions cache of this repository's development branch, key `pi-ml-data-v13-52955853575`.
- **Not published:** no GitHub release, because the corpus holds FineWeb text
  (`data/corpus/v13/LICENSES.json`).
- **Checksums:** recorded in `data/corpus/v13/SHA256SUMS`. Every training session checks them again.

## Checks (scripts/verify_pack.py)

| check | result |
|---|---|
| SHA256 of all 14 files against the pack's SHA256SUMS | ok |
| tokenizer identical to V12 (sha256 1692a103…bd75d4 in the pack, in V12 and in meta.json) | ok |
| train tokens: train.bin = pack report = meta.json | 1,407,324,428 |
| train.lang.bin length | 1,407,324,428 (one byte per token) |
| V12 part: first 220,814,530 tokens and language bytes | byte-identical |
| validation files (val.bin, 8 × val.<lang>.bin, val.texts.jsonl) | identical to V12 |
| token ids | max 31,999 < 32,000 |
| the appended part ends with EOS | ok |
| EOS in the appended part = documents kept | 1,283,046 = 1,283,046 |
| empty documents | 0 |
| language changes not right after an EOS | 0 |
| unknown language codes | 0 |
| tokens per language counted = meta.json | ok |

## Tokens by language

| lang | tokens | share |
|---|---|---|
| ko | 481,608,369 | 34.2% |
| en | 100,539,651 | 7.1% |
| ja | 129,495,148 | 9.2% |
| zh-Hans | 165,226,961 | 11.7% |
| zh-Hant | 105,914,145 | 7.5% |
| ru | 168,358,743 | 12.0% |
| es | 137,008,861 | 9.7% |
| pt | 119,172,550 | 8.5% |

## Licenses (scripts/check_corpus_licenses.py)

| source | tokens | license | public release |
|---|---|---|---|
| fineweb2 | 568,196,044 | ODC-By 1.0 | unclear |
| fineweb2_hq | 336,249,625 | ODC-By 1.0 | unclear |
| v12_base | 220,814,530 | mixed, contains FineWeb | unclear |
| kowiki | 201,645,219 | CC BY-SA 4.0 | yes, with attribution |
| fineweb_en | 56,527,603 | ODC-By 1.0 | unclear |
| kowikisource | 22,570,955 | CC BY-SA 4.0 | yes, with attribution |
| kowikibooks | 1,320,452 | CC BY-SA 4.0 | yes, with attribution |

**Public release allowed: no.** FineWeb text (961M appended tokens plus part of V12) has no clear right to be
republished. Only the Wikimedia part (225.5M tokens) could be published, with attribution under CC BY-SA 4.0;
it is not published separately.

How the 105M run switches to this corpus: `docs/NEXTGEN_DATA_SWITCH.md`.

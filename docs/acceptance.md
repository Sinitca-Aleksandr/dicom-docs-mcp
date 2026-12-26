# Acceptance run — 2026e

Generated 2026-12-26T08:16:31+00:00 · index key `2026e-b17a4407` · config: I:\git\dicom-docs-mcp\.cache\build-config.toml

## Index counts

| metric | value |
|---|---|
| chunks | 133355 |
| data elements | 5223 |
| IODs | 176 |
| parts | 21 |
| edition | 2026e |
| vector dim | 384 |

## Build timing

- started: n/a
- finished: n/a
- total duration: n/a
- per-stage time: n/a — the build pipeline does not persist per-stage timings (plan §5.5)
- embedding throughput: n/a — no job state on disk

## S1 — one registry record from four notations

| notation | ok | detail |
|---|---|---|
| `(0010,0010)` | yes | tag (0010,0010), match_kind=registry, registry Patient's Name (PN) |
| `0010.0010` | yes | tag (0010,0010), match_kind=registry, registry Patient's Name (PN) |
| `1048592` | yes | tag (0010,0010), match_kind=registry, registry Patient's Name (PN) |
| `PatientName` | yes | tag (0010,0010), match_kind=registry, registry Patient's Name (PN) |

## S2 — retrieval quality (Recall@5, MRR, latency)

| group | queries | passed | Recall@5 | MRR | p50 | p95 |
|---|---|---|---|---|---|---|
| tag-en | 28 | 26 | 0.929 | 0.911 | 58 ms | 100 ms |
| desc-en | 16 | 16 | 1.000 | 0.896 | 89 ms | 137 ms |
| ru | 12 | 11 | 0.917 | 0.850 | 22 ms | 43 ms |
| overall | 56 | 53 | 0.946 | 0.893 | 56 ms | 135 ms |

S2 thresholds: desc-en ≥ 0.70, ru ≥ 0.70, tag-en ≥ 0.80 → MET

## Failing queries

| id | kind | lang | rank | query |
|---|---|---|---|---|
| tag-en-06 | tag | en | — | Resolve the packed tag 1048592 to its data element |
| tag-en-16 | tag | en | — | WindowCenter and WindowWidth: which tags are they? |
| ru-11 | tag | ru | — | Какой тег у атрибута ConvolutionKernel? |

## Deep links

20/20 links answered 200; 3/3 streamed samples held their anchor.

| url | status | anchor | error |
|---|---|---|---|
| https://dicom.nema.org/medical/dicom/current/output/html/part01.html#chapter_Notice | 200 | yes |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part02.html#chapter_Notice | 200 | yes |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part03.html#chapter_Notice | 200 | yes |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part04.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part05.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part06.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part07.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part08.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part10.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part11.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part12.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part14.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part15.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part16.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part17.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part18.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part19.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part20.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part21.html#chapter_Notice | 200 | — |  |
| https://dicom.nema.org/medical/dicom/current/output/html/part22.html#chapter_Notice | 200 | — |  |

## Success criteria status

| # | criterion | status |
|---|---|---|
| S1 | four notations resolve to one registry record | MET |
| S2 | Recall@5 thresholds per group | MET |
| S3 | first launch ≤ 15 min, initialize < 2 s | build timing above; lifecycle covered by unit tests |
| S4 | part/modality/IOD filters per §5.9 | covered by the It14 unit tests; this run searches unfiltered |
| S5 | a failed update keeps the previous index | covered by the It15 lifecycle tests |

## Known gaps

- query tag-en-06 (tag/en) did not pass: Resolve the packed tag 1048592 to its data element
- query tag-en-16 (tag/en) did not pass: WindowCenter and WindowWidth: which tags are they?
- query ru-11 (tag/ru) did not pass: Какой тег у атрибута ConvolutionKernel?
- the last build job state holds no start/finish pair; total build time is n/a.

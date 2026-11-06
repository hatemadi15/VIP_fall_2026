# VIP Fall 2026 Kaggle Batch Results

**Report date:** November 6, 2026  
**Repository:** `hatemadi15/VIP_fall_2026`  
**Runbook reference:** `4bb2d760c2474ba8c3679b34d47920435f8a3b80`  
**Kaggle notebook versions:** Version 1 for all four jobs

Three jobs succeeded. SPINEPS reached its session checkpoint after processing 254 of 490 exams. Its label-map check flagged an unexpected value, and checkpoint persistence still needs verification.

| Job | Runtime | Result | Saved output |
| --- | --- | --- | --- |
| TotalSpineSeg | 2 × Tesla T4 | 490 succeeded, 0 failed, 0 remaining. Label-map check passed. | 23.37 MB |
| SPINEPS | 2 × Tesla T4 | 254 succeeded, 0 processing failures, 236 not started. Unexpected label `main:101`. | Unverified. Kaggle displayed 0 B at last inspection. |
| Gold preprocessing | CPU | Dataset 101. 332 training exams, all expert, and 76 test exams. Integrity checks passed. | 4.37 GB |
| Mix preprocessing | CPU | Dataset 102. 914 training exams, including 365 expert, and 76 test exams. Integrity checks passed. | 11.56 GB |

All timestamps use Beirut time (UTC+02:00). Start and end times are from notebook log records.

| Job | Started | Stage ended |
| --- | --- | --- |
| TotalSpineSeg | 2026-11-05 14:21:29.568951 | 2026-11-05 20:01:13.999203 |
| SPINEPS | 2026-11-05 14:27:33.270007 | 2026-11-06 01:33:17.963917 |
| Gold preprocessing | 2026-11-05 14:31:49.189050 | 2026-11-05 15:08:40.070572 |
| Mix preprocessing | 2026-11-05 14:34:42.000354 | Exact timestamp unavailable. Kaggle reported a runtime of 1,723.4 seconds. |

## SPINEPS handoff

The SPINEPS stage reported 664.9 minutes and requested a continuation with its prior version’s output attached. The runbook calls for review of unexpected labels before continuing. Resolve the meaning and handling of `main:101`, then confirm the saved private Version 1 output and available GPU quota before resuming the remaining 236 exams. No continuation was submitted.

## Private Kaggle records

- TotalSpineSeg used `totalspineseg==20260730`, `nnunetv2==2.6.2`, and `kornia==0.8.2`. Median processing time was 81 seconds per exam (66–126 seconds). Its saved provenance records 950 package versions and five model files. [Logs](https://www.kaggle.com/code/youssufkarake/spinebench-tool-totalspineseg/log) · [Output](https://www.kaggle.com/code/youssufkarake/spinebench-tool-totalspineseg/output)
- SPINEPS used `spineps==2.1.3`. [Logs](https://www.kaggle.com/code/youssufkarake/spinebench-tool-spineps/log) · [Output page](https://www.kaggle.com/code/youssufkarake/spinebench-tool-spineps/output)
- Gold preprocessing prepared `Dataset101_CSpineSegGold`. [Logs](https://www.kaggle.com/code/youssufkarake/spinebench-prepare-gold/log) · [Output](https://www.kaggle.com/code/youssufkarake/spinebench-prepare-gold/output)
- Mix preprocessing prepared `Dataset102_CSpineSegMix`. [Logs](https://www.kaggle.com/code/youssufkarake/spinebench-prepare-mix/log) · [Output](https://www.kaggle.com/code/youssufkarake/spinebench-prepare-mix/output)

The report contains aggregate results only. Keep medical images, masks, patient identifiers, and patient-level manifests in the private Kaggle workspace.

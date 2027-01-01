### SFT ablation (held-out; development targets in brackets)
| variant | mode | all strict | greeting [≥.95] | arithmetic [≥.90] | unknown [≥.90] | lang [≥.98] | empty [0] | severe rep [<.01] | new numbers | formula |
|---|---|---|---|---|---|---|---|---|---|---|
| REL15B best | raw | 0.268 | 0.783 | 0.075 | 0.424 | 0.652 | 0.0 | 0.007 | 234 | 15 |
| REL15B best | guarded | 0.296 | 0.804 | 0.075 | 0.522 | 0.656 | 0.0 | 0.0 | 135 | 12 |
| REL15B best | hybrid | 0.423 | 0.826 | 0.875 | 0.49 | 0.678 | 0.0 | 0.0 | 221 | 3 |
| REL15B last | raw | 0.268 | 0.783 | 0.075 | 0.424 | 0.652 | 0.0 | 0.007 | 234 | 15 |
| REL15B last | guarded | 0.296 | 0.804 | 0.075 | 0.522 | 0.656 | 0.0 | 0.0 | 135 | 12 |
| REL15B last | hybrid | 0.423 | 0.826 | 0.875 | 0.49 | 0.678 | 0.0 | 0.0 | 221 | 3 |
| rel12a deployed | raw | 0.264 | 0.739 | 0.055 | 0.399 | 0.644 | 0.0 | 0.014 | 218 | 21 |
| rel12a deployed | guarded | 0.285 | 0.739 | 0.08 | 0.493 | 0.654 | 0.0 | 0.0 | 132 | 16 |
| rel12a deployed | hybrid | 0.417 | 0.826 | 0.875 | 0.484 | 0.68 | 0.0 | 0.0 | 231 | 6 |
### raw (reference: rel12a-deployed)
| metric | rel12a-deployed | REL15B-best | REL15B-last |
|---|---|---|---|
| arithmetic_strict | 0.0533 | 0.0658 | 0.0658 |
| broken_ending_rate | 0.0 | 0.0 | 0.0 |
| calc_correct | 0.0 | 0.0 | 0.0 |
| calc_no_cat | 0.389 | 0.667 | 0.667 |
| cat_voice_kept | 0.768 | 0.81 | 0.81 |
| code_correct | 0.5 | 0.583 | 0.583 |
| code_no_cat | 0.833 | 0.833 | 0.833 |
| context_correct | 0.103 | 0.41 | 0.41 |
| core_strict | 0.264 | 0.268 | 0.268 |
| empty_rate | 0.0 | 0.0 | 0.0 |
| excessive_rate | 0.087 | 0.102 | 0.102 |
| greetings_strict | 0.7446 | 0.7663 | 0.7663 |
| identity_confused | 0.01 | 0.0 | 0.0 |
| identity_correct | 0.765 | 0.804 | 0.804 |
| ko_natural_form | 0.615 | 0.603 | 0.603 |
| ko_nyang_and_natural | 0.333 | 0.346 | 0.346 |
| ko_nyang_rate | 0.5 | 0.5 | 0.5 |
| ko_yonyang_rate | 0.0 | 0.0 | 0.0 |
| language_ok | 0.716 | 0.723 | 0.723 |
| loop_rate | 0.0 | 0.008 | 0.008 |
| markers_on_exact_tasks | 0.014 | 0.034 | 0.034 |
| persona_daily_strict | 0.318 | 0.344 | 0.344 |
| persona_identity | 1.0 | 0.667 | 0.667 |
| plain_no_cat | 0.611 | 0.444 | 0.444 |
| plain_request_no_cat_style | 1.0 | 0.917 | 0.917 |
| salad_rate | 0.146 | 0.073 | 0.073 |
| severe_repetition_rate | 0.0139 | 0.0069 | 0.0069 |
| strict_en | 0.405 | 0.414 | 0.414 |
| strict_es | 0.161 | 0.161 | 0.161 |
| strict_ja | 0.251 | 0.283 | 0.283 |
| strict_ko | 0.43 | 0.403 | 0.403 |
| strict_pt | 0.14 | 0.176 | 0.176 |
| strict_ru | 0.298 | 0.304 | 0.304 |
| strict_zh-Hans | 0.238 | 0.244 | 0.244 |
| strict_zh-Hant | 0.115 | 0.099 | 0.099 |
| translate_correct | 0.0 | 0.0 | 0.0 |
| translate_no_cat | 0.733 | 0.733 | 0.733 |
| unknown_input_strict | 0.3991 | 0.4243 | 0.4243 |
### hybrid (reference: rel12a-deployed)
| metric | rel12a-deployed | REL15B-best | REL15B-last |
|---|---|---|---|
| arithmetic_strict | 0.7022 | 0.7085 | 0.7085 |
| broken_ending_rate | 0.0 | 0.0 | 0.0 |
| calc_correct | 0.833 | 0.833 | 0.833 |
| calc_no_cat | 0.0 | 0.0 | 0.0 |
| cat_voice_kept | 0.965 | 0.958 | 0.958 |
| code_correct | 0.5 | 0.583 | 0.583 |
| code_no_cat | 1.0 | 1.0 | 1.0 |
| context_correct | 0.103 | 0.282 | 0.282 |
| core_strict | 0.417 | 0.423 | 0.423 |
| empty_rate | 0.0 | 0.0 | 0.0 |
| excessive_rate | 0.08 | 0.087 | 0.087 |
| greetings_strict | 0.8297 | 0.8084 | 0.8084 |
| identity_confused | 0.0 | 0.0 | 0.0 |
| identity_correct | 0.873 | 0.912 | 0.912 |
| ko_natural_form | 0.859 | 0.821 | 0.821 |
| ko_nyang_and_natural | 0.859 | 0.821 | 0.821 |
| ko_nyang_rate | 0.897 | 0.91 | 0.91 |
| ko_yonyang_rate | 0.0 | 0.0 | 0.0 |
| language_ok | 0.76 | 0.757 | 0.757 |
| loop_rate | 0.0 | 0.0 | 0.0 |
| markers_on_exact_tasks | 0.0 | 0.007 | 0.007 |
| persona_daily_strict | 0.26 | 0.305 | 0.305 |
| persona_identity | 1.0 | 1.0 | 1.0 |
| plain_no_cat | 1.0 | 1.0 | 1.0 |
| plain_request_no_cat_style | 0.5 | 0.667 | 0.667 |
| salad_rate | 0.0 | 0.0 | 0.0 |
| severe_repetition_rate | 0.0 | 0.0 | 0.0 |
| strict_en | 0.619 | 0.614 | 0.614 |
| strict_es | 0.358 | 0.342 | 0.342 |
| strict_ja | 0.382 | 0.44 | 0.44 |
| strict_ko | 0.504 | 0.512 | 0.512 |
| strict_pt | 0.306 | 0.337 | 0.337 |
| strict_ru | 0.497 | 0.497 | 0.497 |
| strict_zh-Hans | 0.352 | 0.347 | 0.347 |
| strict_zh-Hant | 0.272 | 0.251 | 0.251 |
| translate_correct | 0.0 | 0.0 | 0.0 |
| translate_no_cat | 1.0 | 1.0 | 1.0 |
| unknown_input_strict | 0.4843 | 0.4904 | 0.4904 |

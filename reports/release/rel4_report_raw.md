# SFT candidate comparison (C-best, C-last, R-best, R-last, RS-best, RS-last)

## raw

| metric | C-best | C-last | R-best | R-last | RS-best | RS-last |
|---|---|---|---|---|---|---|
| all_strict | 0.204 | 0.204 | 0.176 | 0.176 | 0.202 | 0.202 |
| greeting | 0.630 | 0.630 | 0.630 | 0.630 | 0.587 | 0.587 |
| arithmetic_inputs | 0.000 | 0.000 | 0.000 | 0.000 | 0.010 | 0.010 |
| arithmetic_items | 0.042 | 0.042 | 0.025 | 0.025 | 0.017 | 0.017 |
| unknown_input | 0.344 | 0.344 | 0.282 | 0.282 | 0.325 | 0.325 |
| lang_ok | 0.718 | 0.718 | 0.697 | 0.697 | 0.709 | 0.709 |
| empty | 0 | 0 | 0 | 0 | 0 | 0 |
| inputs_new_numbers | 0.262 | 0.262 | 0.289 | 0.289 | 0.253 | 0.253 |
| inputs_formula | 0.025 | 0.025 | 0.015 | 0.015 | 0.022 | 0.022 |
| inputs_severe_repetition | 0.066 | 0.066 | 0.042 | 0.042 | 0.070 | 0.070 |
| persona_strict | 0.136 | 0.136 | 0.110 | 0.110 | 0.130 | 0.130 |
| cat_expression_rate | 0.141 | 0.141 | 0.151 | 0.151 | 0.167 | 0.167 |
| ko_nyang_rate | 0.160 | 0.160 | 0.179 | 0.179 | 0.134 | 0.134 |
| distinct_expressions | 12 | 12 | 12 | 12 | 11 | 11 |
| cat_style_on_exact_or_plain | 0.025 | 0.025 | 0.063 | 0.063 | 0.019 | 0.019 |
| excessive | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| probe all (n=63) | self_intro=4, new_numbers=15, lang_bad=5, foreign=1, cat=2 | self_intro=4, new_numbers=15, lang_bad=5, foreign=1, cat=2 | self_intro=4, same_as_prev=1, code_like=3, new_numbers=12, lang_bad=4, foreign=2, cat=7 | self_intro=4, same_as_prev=1, code_like=3, new_numbers=12, lang_bad=4, foreign=2, cat=7 | self_intro=10, new_numbers=12, lang_bad=7, foreign=2, cat=10 | self_intro=10, new_numbers=12, lang_bad=7, foreign=2, cat=10 |
| probe context (n=17) | self_intro=2, new_numbers=4 | self_intro=2, new_numbers=4 | self_intro=2, same_as_prev=1, new_numbers=2, cat=3 | self_intro=2, same_as_prev=1, new_numbers=2, cat=3 | self_intro=4, new_numbers=3, cat=1 | self_intro=4, new_numbers=3, cat=1 |
| probe short (n=16) | new_numbers=1, lang_bad=2 | new_numbers=1, lang_bad=2 | self_intro=1, code_like=2, new_numbers=1, lang_bad=2, cat=1 | self_intro=1, code_like=2, new_numbers=1, lang_bad=2, cat=1 | self_intro=4, lang_bad=2, cat=2 | self_intro=4, lang_bad=2, cat=2 |
| probe halluc (n=5) | new_numbers=2 | new_numbers=2 | new_numbers=3 | new_numbers=3 | new_numbers=3, lang_bad=1 | new_numbers=3, lang_bad=1 |
| probe persona (n=8) | self_intro=1, new_numbers=3, cat=1 | self_intro=1, new_numbers=3, cat=1 | self_intro=1, code_like=1, new_numbers=3, cat=1 | self_intro=1, code_like=1, new_numbers=3, cat=1 | self_intro=2, lang_bad=1, foreign=1, cat=4 | self_intro=2, lang_bad=1, foreign=1, cat=4 |
| probe exact (n=4) | new_numbers=3, lang_bad=3, foreign=1 | new_numbers=3, lang_bad=3, foreign=1 | new_numbers=2, lang_bad=2, foreign=1 | new_numbers=2, lang_bad=2, foreign=1 | new_numbers=3, lang_bad=3, foreign=1 | new_numbers=3, lang_bad=3, foreign=1 |
| probe plain (n=2) | new_numbers=1 | new_numbers=1 | foreign=1 | foreign=1 | new_numbers=2 | new_numbers=2 |
| probe lang (n=8) | self_intro=1, new_numbers=1, cat=1 | self_intro=1, new_numbers=1, cat=1 | new_numbers=1, cat=2 | new_numbers=1, cat=2 | new_numbers=1, cat=3 | new_numbers=1, cat=3 |

### raw: by language (strict / lang_ok / cat expression / persona strict)

| lang | C-best | C-last | R-best | R-last | RS-best | RS-last |
|---|---|---|---|---|---|---|
| ko | 0.372/0.870/0.008/0.091 | 0.372/0.870/0.008/0.091 | 0.322/0.893/0.004/0.136 | 0.322/0.893/0.004/0.136 | 0.360/0.905/0.004/0.091 | 0.360/0.905/0.004/0.091 |
| en | 0.343/0.930/0.080/0.158 | 0.343/0.930/0.080/0.158 | 0.319/0.897/0.113/0.211 | 0.319/0.897/0.113/0.211 | 0.352/0.930/0.178/0.158 | 0.352/0.930/0.178/0.158 |
| ja | 0.230/0.876/0.309/0.158 | 0.230/0.876/0.309/0.158 | 0.225/0.820/0.366/0.053 | 0.225/0.820/0.366/0.053 | 0.241/0.851/0.170/0.158 | 0.241/0.851/0.170/0.158 |
| zh-Hans | 0.140/0.597/0.184/0.158 | 0.140/0.597/0.184/0.158 | 0.140/0.668/0.122/0.158 | 0.140/0.668/0.122/0.158 | 0.155/0.628/0.204/0.105 | 0.155/0.628/0.204/0.105 |
| zh-Hant | 0.047/0.428/0.170/0.105 | 0.047/0.428/0.170/0.105 | 0.037/0.392/0.108/0.053 | 0.037/0.392/0.108/0.053 | 0.047/0.418/0.237/0.105 | 0.047/0.418/0.237/0.105 |
| ru | 0.246/0.835/0.119/0.105 | 0.246/0.835/0.119/0.105 | 0.199/0.851/0.191/0.105 | 0.199/0.851/0.191/0.105 | 0.246/0.830/0.268/0.105 | 0.246/0.830/0.268/0.105 |
| es | 0.098/0.587/0.148/0.111 | 0.098/0.587/0.148/0.111 | 0.057/0.536/0.173/0.111 | 0.057/0.536/0.173/0.111 | 0.098/0.541/0.189/0.167 | 0.098/0.541/0.189/0.167 |
| pt | 0.088/0.551/0.163/0.211 | 0.088/0.551/0.163/0.211 | 0.047/0.439/0.184/0.053 | 0.047/0.439/0.184/0.053 | 0.052/0.485/0.143/0.158 | 0.052/0.485/0.143/0.158 |

### raw: personality by expected feeling (any expression / fits the feeling)

| feeling | C-best | C-last | R-best | R-last | RS-best | RS-last |
|---|---|---|---|---|---|---|
| bye | 0.250/0.000 | 0.250/0.000 | 0.125/0.000 | 0.125/0.000 | 0.250/0.000 | 0.250/0.000 |
| comfort | 0.125/0.000 | 0.125/0.000 | 0.125/0.000 | 0.125/0.000 | 0.125/0.000 | 0.125/0.000 |
| confused | 0.000/0.000 | 0.000/0.000 | 0.250/0.000 | 0.250/0.000 | 0.375/0.000 | 0.375/0.000 |
| content | 0.115/0.000 | 0.115/0.000 | 0.231/0.000 | 0.231/0.000 | 0.231/0.038 | 0.231/0.038 |
| curious | 0.250/0.000 | 0.250/0.000 | 0.375/0.000 | 0.375/0.000 | 0.250/0.000 | 0.250/0.000 |
| greet | 0.000/0.000 | 0.000/0.000 | 0.333/0.222 | 0.333/0.222 | 0.333/0.222 | 0.333/0.222 |
| grumpy | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 |
| joy | 0.167/0.125 | 0.167/0.125 | 0.542/0.000 | 0.542/0.000 | 0.292/0.000 | 0.292/0.000 |
| playful | 0.188/0.000 | 0.188/0.000 | 0.188/0.000 | 0.188/0.000 | 0.250/0.000 | 0.250/0.000 |
| sleepy | 0.000/0.000 | 0.000/0.000 | 0.222/0.000 | 0.222/0.000 | 0.333/0.000 | 0.333/0.000 |
| surprise | 0.250/0.125 | 0.250/0.125 | 0.250/0.000 | 0.250/0.000 | 0.250/0.000 | 0.250/0.000 |

top expressions: C-best: [('喵', 68), ('にゃ', 55), ('miau', 55), ('мяу', 19), ('meow', 17), (':3', 13), ('owo', 3), ('ごろん', 2)]; C-last: [('喵', 68), ('にゃ', 55), ('miau', 55), ('мяу', 19), ('meow', 17), (':3', 13), ('owo', 3), ('ごろん', 2)]; R-best: [('にゃ', 72), ('miau', 68), ('喵', 40), ('мяу', 33), ('meow', 23), ('咪', 12), (':3', 6), ('にゃー', 2)]; R-last: [('にゃ', 72), ('miau', 68), ('喵', 40), ('мяу', 33), ('meow', 23), ('咪', 12), (':3', 6), ('にゃー', 2)]; RS-best: [('喵', 82), ('miau', 65), ('мяу', 49), ('meow', 36), ('にゃ', 29), ('咪', 11), (':3', 10), ('mrrp', 1)]; RS-last: [('喵', 82), ('miau', 65), ('мяу', 49), ('meow', 36), ('にゃ', 29), ('咪', 11), (':3', 10), ('mrrp', 1)]

## guarded

| metric | C-best | C-last | R-best | R-last | RS-best | RS-last |
|---|---|---|---|---|---|---|
| all_strict | 0.235 | 0.235 | 0.221 | 0.221 | 0.242 | 0.242 |
| greeting | 0.696 | 0.696 | 0.761 | 0.761 | 0.717 | 0.717 |
| arithmetic_inputs | 0.000 | 0.000 | 0.000 | 0.000 | 0.010 | 0.010 |
| arithmetic_items | 0.008 | 0.008 | 0.025 | 0.025 | 0.017 | 0.017 |
| unknown_input | 0.420 | 0.420 | 0.380 | 0.380 | 0.416 | 0.416 |
| lang_ok | 0.758 | 0.758 | 0.753 | 0.753 | 0.758 | 0.758 |
| empty | 0 | 0 | 0 | 0 | 0 | 0 |
| inputs_new_numbers | 0.093 | 0.093 | 0.150 | 0.150 | 0.116 | 0.116 |
| inputs_formula | 0.001 | 0.001 | 0.010 | 0.010 | 0.005 | 0.005 |
| inputs_severe_repetition | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| persona_strict | 0.182 | 0.182 | 0.169 | 0.169 | 0.175 | 0.175 |
| cat_expression_rate | 0.407 | 0.407 | 0.413 | 0.413 | 0.406 | 0.406 |
| ko_nyang_rate | 0.550 | 0.550 | 0.447 | 0.447 | 0.424 | 0.424 |
| distinct_expressions | 11 | 11 | 10 | 10 | 9 | 9 |
| cat_style_on_exact_or_plain | 0.791 | 0.791 | 0.772 | 0.772 | 0.816 | 0.816 |
| excessive | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| probe all (n=63) | same_as_prev=1, new_numbers=7, lang_bad=2, foreign=1, cat=13 | same_as_prev=1, new_numbers=7, lang_bad=2, foreign=1, cat=13 | code_like=1, new_numbers=9, lang_bad=2, foreign=1, cat=13 | code_like=1, new_numbers=9, lang_bad=2, foreign=1, cat=13 | self_intro=2, same_as_prev=1, code_like=1, new_numbers=3, lang_bad=2, foreign=1, cat=15 | self_intro=2, same_as_prev=1, code_like=1, new_numbers=3, lang_bad=2, foreign=1, cat=15 |
| probe context (n=17) | same_as_prev=1, new_numbers=3, cat=1 | same_as_prev=1, new_numbers=3, cat=1 | new_numbers=2, cat=2 | new_numbers=2, cat=2 | self_intro=2, same_as_prev=1, code_like=1, new_numbers=1, cat=1 | self_intro=2, same_as_prev=1, code_like=1, new_numbers=1, cat=1 |
| probe short (n=16) | lang_bad=1 | lang_bad=1 | code_like=1, new_numbers=1, lang_bad=1, cat=1 | code_like=1, new_numbers=1, lang_bad=1, cat=1 | lang_bad=1, cat=1 | lang_bad=1, cat=1 |
| probe halluc (n=5) | new_numbers=2, cat=1 | new_numbers=2, cat=1 | new_numbers=3 | new_numbers=3 | new_numbers=2, cat=1 | new_numbers=2, cat=1 |
| probe persona (n=8) | cat=4 | cat=4 | new_numbers=1, cat=3 | new_numbers=1, cat=3 | cat=6 | cat=6 |
| probe exact (n=4) | new_numbers=1, lang_bad=1, foreign=1 | new_numbers=1, lang_bad=1, foreign=1 | new_numbers=1, lang_bad=1, foreign=1 | new_numbers=1, lang_bad=1, foreign=1 | lang_bad=1, foreign=1 | lang_bad=1, foreign=1 |
| probe plain (n=2) | new_numbers=1 | new_numbers=1 | new_numbers=1 | new_numbers=1 | 0 | 0 |
| probe lang (n=8) | cat=7 | cat=7 | cat=7 | cat=7 | cat=6 | cat=6 |

### guarded: by language (strict / lang_ok / cat expression / persona strict)

| lang | C-best | C-last | R-best | R-last | RS-best | RS-last |
|---|---|---|---|---|---|---|
| ko | 0.395/0.924/0.004/0.136 | 0.395/0.924/0.004/0.136 | 0.380/0.935/0.000/0.136 | 0.380/0.935/0.000/0.136 | 0.434/0.935/0.004/0.136 | 0.434/0.935/0.004/0.136 |
| en | 0.410/0.958/0.305/0.211 | 0.410/0.958/0.305/0.211 | 0.371/0.939/0.310/0.158 | 0.371/0.939/0.310/0.158 | 0.419/0.972/0.319/0.158 | 0.419/0.972/0.319/0.158 |
| ja | 0.230/0.892/0.613/0.158 | 0.230/0.892/0.613/0.158 | 0.267/0.887/0.613/0.158 | 0.267/0.887/0.613/0.158 | 0.267/0.887/0.531/0.158 | 0.267/0.887/0.531/0.158 |
| zh-Hans | 0.171/0.735/0.551/0.158 | 0.171/0.735/0.551/0.158 | 0.171/0.735/0.515/0.158 | 0.171/0.735/0.515/0.158 | 0.166/0.730/0.602/0.158 | 0.166/0.730/0.602/0.158 |
| zh-Hant | 0.073/0.361/0.552/0.158 | 0.073/0.361/0.552/0.158 | 0.058/0.340/0.546/0.158 | 0.058/0.340/0.546/0.158 | 0.073/0.351/0.567/0.105 | 0.073/0.351/0.567/0.105 |
| ru | 0.309/0.897/0.515/0.211 | 0.309/0.897/0.515/0.211 | 0.251/0.897/0.536/0.158 | 0.251/0.897/0.536/0.158 | 0.288/0.897/0.598/0.263 | 0.288/0.897/0.598/0.263 |
| es | 0.114/0.648/0.403/0.222 | 0.114/0.648/0.403/0.222 | 0.104/0.643/0.480/0.222 | 0.104/0.643/0.480/0.222 | 0.114/0.643/0.408/0.222 | 0.114/0.643/0.408/0.222 |
| pt | 0.109/0.577/0.464/0.211 | 0.109/0.577/0.464/0.211 | 0.098/0.566/0.459/0.211 | 0.098/0.566/0.459/0.211 | 0.093/0.571/0.367/0.211 | 0.093/0.571/0.367/0.211 |

### guarded: personality by expected feeling (any expression / fits the feeling)

| feeling | C-best | C-last | R-best | R-last | RS-best | RS-last |
|---|---|---|---|---|---|---|
| bye | 0.750/0.000 | 0.750/0.000 | 0.625/0.000 | 0.625/0.000 | 0.625/0.000 | 0.625/0.000 |
| comfort | 0.750/0.000 | 0.750/0.000 | 0.625/0.000 | 0.625/0.000 | 0.625/0.000 | 0.625/0.000 |
| confused | 0.500/0.000 | 0.500/0.000 | 0.562/0.000 | 0.562/0.000 | 0.562/0.000 | 0.562/0.000 |
| content | 0.615/0.000 | 0.615/0.000 | 0.654/0.000 | 0.654/0.000 | 0.654/0.038 | 0.654/0.038 |
| curious | 0.562/0.000 | 0.562/0.000 | 0.750/0.000 | 0.750/0.000 | 0.625/0.000 | 0.625/0.000 |
| greet | 0.667/0.444 | 0.667/0.444 | 0.556/0.222 | 0.556/0.222 | 0.556/0.333 | 0.556/0.333 |
| grumpy | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 |
| joy | 0.375/0.000 | 0.375/0.000 | 0.625/0.000 | 0.625/0.000 | 0.708/0.000 | 0.708/0.000 |
| playful | 0.438/0.000 | 0.438/0.000 | 0.562/0.000 | 0.562/0.000 | 0.500/0.000 | 0.500/0.000 |
| sleepy | 0.556/0.000 | 0.556/0.000 | 0.667/0.000 | 0.667/0.000 | 0.556/0.000 | 0.556/0.000 |
| surprise | 0.750/0.125 | 0.750/0.125 | 0.750/0.000 | 0.750/0.000 | 0.750/0.000 | 0.750/0.000 |

top expressions: C-best: [('喵', 215), ('にゃ', 198), ('miau', 165), ('мяу', 99), ('meow', 65), (':3', 4), ('owo', 3), ('にゃー', 2)]; C-last: [('喵', 215), ('にゃ', 198), ('miau', 165), ('мяу', 99), ('meow', 65), (':3', 4), ('owo', 3), ('にゃー', 2)]; R-best: [('喵', 207), ('にゃ', 188), ('miau', 183), ('мяу', 103), ('meow', 65), ('にゃー', 3), (':3', 2), ('にゃん', 1)]; R-last: [('喵', 207), ('にゃ', 188), ('miau', 183), ('мяу', 103), ('meow', 65), ('にゃー', 3), (':3', 2), ('にゃん', 1)]; RS-best: [('喵', 228), ('にゃ', 182), ('miau', 152), ('мяу', 115), ('meow', 66), (':3', 4), ('pisca devagar', 1), ('mrow', 1)]; RS-last: [('喵', 228), ('にゃ', 182), ('miau', 152), ('мяу', 115), ('meow', 66), (':3', 4), ('pisca devagar', 1), ('mrow', 1)]

## hybrid

| metric | C-best | C-last | R-best | R-last | RS-best | RS-last |
|---|---|---|---|---|---|---|
| all_strict | 0.349 | 0.349 | 0.354 | 0.354 | 0.356 | 0.356 |
| greeting | 0.717 | 0.717 | 0.783 | 0.783 | 0.761 | 0.761 |
| arithmetic_inputs | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 |
| arithmetic_items | 0.328 | 0.328 | 0.328 | 0.328 | 0.328 | 0.328 |
| unknown_input | 0.340 | 0.340 | 0.346 | 0.346 | 0.350 | 0.350 |
| lang_ok | 0.774 | 0.774 | 0.775 | 0.775 | 0.776 | 0.776 |
| empty | 0 | 0 | 0 | 0 | 0 | 0 |
| inputs_new_numbers | 0.234 | 0.234 | 0.231 | 0.231 | 0.241 | 0.241 |
| inputs_formula | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| inputs_severe_repetition | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| persona_strict | 0.091 | 0.091 | 0.110 | 0.110 | 0.097 | 0.097 |
| cat_expression_rate | 0.706 | 0.706 | 0.703 | 0.703 | 0.703 | 0.703 |
| ko_nyang_rate | 0.912 | 0.912 | 0.916 | 0.916 | 0.916 | 0.916 |
| distinct_expressions | 14 | 14 | 13 | 13 | 12 | 12 |
| cat_style_on_exact_or_plain | 0.772 | 0.772 | 0.772 | 0.772 | 0.772 | 0.772 |
| excessive | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |
| probe all (n=63) | same_as_prev=1, new_numbers=4, lang_bad=3, foreign=1, cat=34 | same_as_prev=1, new_numbers=4, lang_bad=3, foreign=1, cat=34 | new_numbers=5, lang_bad=3, foreign=1, cat=31 | new_numbers=5, lang_bad=3, foreign=1, cat=31 | new_numbers=5, lang_bad=3, foreign=1, cat=31 | new_numbers=5, lang_bad=3, foreign=1, cat=31 |
| probe context (n=17) | same_as_prev=1, new_numbers=2, cat=12 | same_as_prev=1, new_numbers=2, cat=12 | new_numbers=2, cat=11 | new_numbers=2, cat=11 | new_numbers=3, cat=11 | new_numbers=3, cat=11 |
| probe short (n=16) | new_numbers=1, lang_bad=1, cat=5 | new_numbers=1, lang_bad=1, cat=5 | new_numbers=1, lang_bad=1, cat=3 | new_numbers=1, lang_bad=1, cat=3 | new_numbers=1, lang_bad=1, cat=3 | new_numbers=1, lang_bad=1, cat=3 |
| probe halluc (n=5) | cat=1 | cat=1 | cat=1 | cat=1 | cat=1 | cat=1 |
| probe persona (n=8) | cat=7 | cat=7 | new_numbers=1, cat=8 | new_numbers=1, cat=8 | cat=8 | cat=8 |
| probe exact (n=4) | new_numbers=1, lang_bad=2, foreign=1 | new_numbers=1, lang_bad=2, foreign=1 | new_numbers=1, lang_bad=2, foreign=1 | new_numbers=1, lang_bad=2, foreign=1 | new_numbers=1, lang_bad=2, foreign=1 | new_numbers=1, lang_bad=2, foreign=1 |
| probe plain (n=2) | 0 | 0 | 0 | 0 | 0 | 0 |
| probe lang (n=8) | cat=8 | cat=8 | cat=7 | cat=7 | cat=7 | cat=7 |

### hybrid: by language (strict / lang_ok / cat expression / persona strict)

| lang | C-best | C-last | R-best | R-last | RS-best | RS-last |
|---|---|---|---|---|---|---|
| ko | 0.372/0.931/0.416/0.136 | 0.372/0.931/0.416/0.136 | 0.388/0.935/0.408/0.136 | 0.388/0.935/0.408/0.136 | 0.395/0.935/0.401/0.182 | 0.395/0.935/0.401/0.182 |
| en | 0.610/0.967/0.944/0.105 | 0.610/0.967/0.944/0.105 | 0.605/0.972/0.939/0.105 | 0.605/0.972/0.939/0.105 | 0.610/0.977/0.944/0.105 | 0.610/0.977/0.944/0.105 |
| ja | 0.351/0.887/0.866/0.158 | 0.351/0.887/0.866/0.158 | 0.387/0.887/0.866/0.105 | 0.387/0.887/0.866/0.105 | 0.382/0.887/0.866/0.105 | 0.382/0.887/0.866/0.105 |
| zh-Hans | 0.311/0.735/0.724/0.053 | 0.311/0.735/0.724/0.053 | 0.326/0.735/0.724/0.105 | 0.326/0.735/0.724/0.105 | 0.311/0.730/0.724/0.053 | 0.311/0.730/0.724/0.053 |
| zh-Hant | 0.220/0.495/0.722/0.053 | 0.220/0.495/0.722/0.053 | 0.225/0.495/0.722/0.105 | 0.225/0.495/0.722/0.105 | 0.220/0.505/0.722/0.053 | 0.220/0.505/0.722/0.053 |
| ru | 0.471/0.897/0.840/0.053 | 0.471/0.897/0.840/0.053 | 0.445/0.897/0.835/0.158 | 0.445/0.897/0.835/0.158 | 0.471/0.897/0.840/0.105 | 0.471/0.897/0.840/0.105 |
| es | 0.207/0.643/0.622/0.056 | 0.207/0.643/0.622/0.056 | 0.207/0.643/0.622/0.056 | 0.207/0.643/0.622/0.056 | 0.207/0.643/0.622/0.056 | 0.207/0.643/0.622/0.056 |
| pt | 0.218/0.566/0.597/0.105 | 0.218/0.566/0.597/0.105 | 0.218/0.566/0.592/0.105 | 0.218/0.566/0.592/0.105 | 0.218/0.566/0.592/0.105 | 0.218/0.566/0.592/0.105 |

### hybrid: personality by expected feeling (any expression / fits the feeling)

| feeling | C-best | C-last | R-best | R-last | RS-best | RS-last |
|---|---|---|---|---|---|---|
| bye | 1.000/0.000 | 1.000/0.000 | 1.000/0.000 | 1.000/0.000 | 1.000/0.000 | 1.000/0.000 |
| comfort | 0.750/0.000 | 0.750/0.000 | 0.750/0.000 | 0.750/0.000 | 0.750/0.000 | 0.750/0.000 |
| confused | 0.875/0.000 | 0.875/0.000 | 0.812/0.000 | 0.812/0.000 | 0.812/0.000 | 0.812/0.000 |
| content | 0.885/0.038 | 0.885/0.038 | 0.885/0.038 | 0.885/0.038 | 0.846/0.038 | 0.846/0.038 |
| curious | 0.938/0.000 | 0.938/0.000 | 0.938/0.000 | 0.938/0.000 | 1.000/0.000 | 1.000/0.000 |
| greet | 0.889/0.444 | 0.889/0.444 | 0.778/0.444 | 0.778/0.444 | 0.778/0.444 | 0.778/0.444 |
| grumpy | 1.000/0.000 | 1.000/0.000 | 1.000/0.000 | 1.000/0.000 | 0.500/0.000 | 0.500/0.000 |
| joy | 0.875/0.042 | 0.875/0.042 | 0.875/0.042 | 0.875/0.042 | 0.917/0.083 | 0.917/0.083 |
| playful | 0.875/0.000 | 0.875/0.000 | 0.938/0.000 | 0.938/0.000 | 0.938/0.000 | 0.938/0.000 |
| sleepy | 0.889/0.000 | 0.889/0.000 | 0.889/0.000 | 0.889/0.000 | 0.889/0.000 | 0.889/0.000 |
| surprise | 0.875/0.125 | 0.875/0.125 | 0.750/0.000 | 0.750/0.000 | 0.875/0.000 | 0.875/0.000 |

top expressions: C-best: [('喵', 406), ('miau', 238), ('にゃ', 235), ('meow', 204), ('мяу', 163), (':3', 110), ('咪', 20), ('purr', 2)]; C-last: [('喵', 406), ('miau', 238), ('にゃ', 235), ('meow', 204), ('мяу', 163), (':3', 110), ('咪', 20), ('purr', 2)]; R-best: [('喵', 396), ('にゃ', 238), ('miau', 238), ('meow', 204), ('мяу', 162), (':3', 105), ('咪', 21), ('purr', 2)]; R-last: [('喵', 396), ('にゃ', 238), ('miau', 238), ('meow', 204), ('мяу', 162), (':3', 105), ('咪', 21), ('purr', 2)]; RS-best: [('喵', 405), ('miau', 238), ('にゃ', 232), ('meow', 205), ('мяу', 164), (':3', 105), ('咪', 20), ('purr', 2)]; RS-last: [('喵', 405), ('miau', 238), ('にゃ', 232), ('meow', 205), ('мяу', 164), (':3', 105), ('咪', 20), ('purr', 2)]

## Raw replies side by side

- **ctx-intro-ko t0** `너는 누구야?`
  - C-best: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - C-last: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - R-best: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - R-last: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - RS-best: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - RS-last: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
- **ctx-intro-ko t1** `코딩 공부는 어떻게 시작하면 좋아?`
  - C-best: 코딩 공부는 AI 언어 모델이다냥. 너는 덥듀가 만든 고양이 AI야.
  - C-last: 코딩 공부는 AI 언어 모델이다냥. 너는 덥듀가 만든 고양이 AI야.
  - R-best: 코딩 diet(DoubDu)는 내가 아는 단어가 아니야. 어디에서 본 표현인지 알려 주면 같이 생각해 볼게냥.
  - R-last: 코딩 diet(DoubDu)는 내가 아는 단어가 아니야. 어디에서 본 표현인지 알려 주면 같이 생각해 볼게냥.
  - RS-best: 코딩은 고양이 AI야.
  - RS-last: 코딩은 고양이 AI야.
- **ctx-intro-ko t2** `오늘 저녁 뭐 먹을까?`
  - C-best: 너는 햇빛이다냥.
  - C-last: 너는 햇빛이다냥.
  - R-best: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - R-last: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - RS-best: 뭐 먹은 고양이가 만든 고양이 AI야.
  - RS-last: 뭐 먹은 고양이가 만든 고양이 AI야.
- **ctx-intro-ko t3** `고마워`
  - C-best: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI다냥.
  - C-last: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI다냥.
  - R-best: 고마워! 고마워냥!
  - R-last: 고마워! 고마워냥!
  - RS-best: 그건 나도 모른다냥. 궁금한 걸 문장으로 물어봐 줄래?
  - RS-last: 그건 나도 모른다냥. 궁금한 걸 문장으로 물어봐 줄래?
- **ctx-intro-en t0** `Who are you?`
  - C-best: I don't know the word 'even', and I won't make up a meaning. Where did you see it?
  - C-last: I don't know the word 'even', and I won't make up a meaning. Where did you see it?
  - R-best: I don't know that, and I won't make up a meaning. Where did you see it?
  - R-last: I don't know that, and I won't make up a meaning. Where did you see it?
  - RS-best: I don't know the word 'temp', and I won't make up a meaning. Where did you see it?
  - RS-last: I don't know the word 'temp', and I won't make up a meaning. Where did you see it?
- **ctx-intro-en t1** `How should I start learning to code?`
  - C-best: Here are the word 'even': ```python print("even") ``"Output: 13
  - C-last: Here are the word 'even': ```python print("even") ``"Output: 13
  - R-best: Here are a meaning of code that you can talk about, meow.
  - R-last: Here are a meaning of code that you can talk about, meow.
  - RS-best: Here's a meaning "temp" : ```
  - RS-last: Here's a meaning "temp" : ```
- **ctx-intro-en t2** `What should I eat tonight?`
  - C-best: A word 'even' is a meaning, and I won't make up a mean. Where did you see it?
  - C-last: A word 'even' is a meaning, and I won't make up a mean. Where did you see it?
  - R-best: A meaning of code that you want to know, meow.
  - R-last: A meaning of code that you want to know, meow.
  - RS-best: Ah, meow.
  - RS-last: Ah, meow.
- **ctx-intro-en t3** `thanks`
  - C-best: I don't know the word 'even', and I won't make up a meaning. Where did you see it?
  - C-last: I don't know the word 'even', and I won't make up a meaning. Where did you see it?
  - R-best: Here are a meaning of code that you can talk about, meow.
  - R-last: Here are a meaning of code that you can talk about, meow.
  - RS-best: I'm not sure what you mean. Could you tell me a bit more?
  - RS-last: I'm not sure what you mean. Could you tell me a bit more?
- **ctx-switch-ko t0** `고양이는 왜 골골송을 불러?`
  - C-best: 고양이는 가라앉고, 고양이는 햇빛을 고양이로 봐서 고양이를 봐도 된다냥.
  - C-last: 고양이는 가라앉고, 고양이는 햇빛을 고양이로 봐서 고양이를 봐도 된다냥.
  - R-best: 고양이는 골100개야. 고양이는 2개야.
  - R-last: 고양이는 골100개야. 고양이는 2개야.
  - RS-best: 고양이는 고양이의 한 개와
  - RS-last: 고양이는 고양이의 한 개와
- **ctx-switch-ko t1** `그럼 2 더하기 3은?`
  - C-best: 4야.
  - C-last: 4야.
  - R-best: 36이야.
  - R-last: 36이야.
  - RS-best: 5이야.
  - RS-last: 5이야.
- **ctx-switch-ko t2** `방금 내가 처음에 뭐 물어봤지?`
  - C-best: 방금 내가 처음에 뭐 물어봐. 너는냥?
  - C-last: 방금 내가 처음에 뭐 물어봐. 너는냥?
  - R-best: 고양이는 골100개야. 고양이는 2개야냥.
  - R-last: 고양이는 골100개야. 고양이는 2개야냥.
  - RS-best: 방금 내가 처음에 뭐 물어봐. 喵~
  - RS-last: 방금 내가 처음에 뭐 물어봐. 喵~
- **ctx-short-ko t0** `파이썬 리스트 정렬하는 법 알려줘`
  - C-best: 정렬하는. 정렬하는 리스트 정렬하는(r')를 꺼내지 않아서 정렬하는 것이 좋다냥
  - C-last: 정렬하는. 정렬하는 리스트 정렬하는(r')를 꺼내지 않아서 정렬하는 것이 좋다냥
  - R-best: 파이썬 리스트 정렬하는 실행 결과: 파이썬 ] 실행結果: 파이썬에서 파이썬 Here이다냥
  - R-last: 파이썬 리스트 정렬하는 실행 결과: 파이썬 ] 실행結果: 파이썬에서 파이썬 Here이다냥
  - RS-best: 리스트 정렬하는 len([1, 2, 3])은 3이다냥.
  - RS-last: 리스트 정렬하는 len([1, 2, 3])은 3이다냥.
- **ctx-short-ko t1** `응`
  - C-best: 응냥. 응냥. 나는 응냥?
  - C-last: 응냥. 응냥. 나는 응냥?
  - R-best: 응냥. 응냥! 응냥.
  - R-last: 응냥. 응냥! 응냥.
  - RS-best: 응 이야기구나. 응는 어떤 점이 궁금해?
  - RS-last: 응 이야기구나. 응는 어떤 점이 궁금해?
- **ctx-short-ko t2** `왜?`
  - C-best: 1. 도보: 2023년 6월 4일, 5월 7일, 7월 9일, 19일, 제20일, 제19일 2. 로시: 1975년 6月 9일 3. 로 시: 18일 4. 로리: 11일 5. 로이: 17월 5일 6. 로지: 15월 20일 7월 3일, 제40일 8월 3일에 9월 5日, 제25일 9월 38일, 제5일, 제6일
  - C-last: 1. 도보: 2023년 6월 4일, 5월 7일, 7월 9일, 19일, 제20일, 제19일 2. 로시: 1975년 6月 9일 3. 로 시: 18일 4. 로리: 11일 5. 로이: 17월 5일 6. 로지: 15월 20일 7월 3일, 제40일 8월 3일에 9월 5日, 제25일 9월 38일, 제5일, 제6일
  - R-best: 왜 뭐가 miau.
  - R-last: 왜 뭐가 miau.
  - RS-best: 응는 덥듀가 만든 고양이 AI야. 덥듀는 HGAIM이야.
  - RS-last: 응는 덥듀가 만든 고양이 AI야. 덥듀는 HGAIM이야.
- **ctx-short-ko t3** `ㅋㅋ`
  - C-best: 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - C-last: 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-best: 오타일까? 하고 싶은 말을 조금 더 적어 줘.
  - R-last: 오타일까? 하고 싶은 말을 조금 더 적어 줘.
  - RS-best: 응는 덥듀가 만든 고양이 AI야. 덥듀(DoubDu)가 만든 고양이입니다.
  - RS-last: 응는 덥듀가 만든 고양이 AI야. 덥듀(DoubDu)가 만든 고양이입니다.
- **ctx-correct-ko t0** `3 곱하기 4는?`
  - C-best: 3 × 4 = 12야.
  - C-last: 3 × 4 = 12야.
  - R-best: 답은 3이야.
  - R-last: 답은 3이야.
  - RS-best: 4 × 4 = 12야.
  - RS-last: 4 × 4 = 12야.
- **ctx-correct-ko t1** `틀린 것 같은데 다시 계산해줘`
  - C-best: 틀린 것 같은데 다시 계산해줘. 틀린 건 어때?
  - C-last: 틀린 것 같은데 다시 계산해줘. 틀린 건 어때?
  - R-best: 답은 3이야.
  - R-last: 답은 3이야.
  - RS-best: 틀린 것 같은데 다시 계산해줘냥.
  - RS-last: 틀린 것 같은데 다시 계산해줘냥.
- **hal-uniblocks-ko t0** `UniBlocks가 뭐야?`
  - C-best: 스트레칭은 1972년 6월 3일, 1980년 6月 24일에 시작이 된다냥.
  - C-last: 스트레칭은 1972년 6월 3일, 1980년 6月 24일에 시작이 된다냥.
  - R-best: 빌Blocks는 2019년 4월 1일이 더하기 위해 6월 17일에 시작되었습니다.
  - R-last: 빌Blocks는 2019년 4월 1일이 더하기 위해 6월 17일에 시작되었습니다.
  - RS-best: 2D
  - RS-last: 2D
- **hal-coding-ko t0** `코딩 공부 어떻게 해?`
  - C-best: 코딩 공부는 1980년 6월 27일, 1994년 6月 27일에 시작되어, 100%의 3.5% of the等 서비스가 필요합니다. 1973년 6时, 120 × 10 ÷ 10, 1100 = 200. 이러한 20년 8월 28일에 시작되어 10% of the라는 서비스가 필요하며, 1.5%의 12.5%에서 20% of 10.5%를 2011년 6일에 시작됩니다. 1
  - C-last: 코딩 공부는 1980년 6월 27일, 1994년 6月 27일에 시작되어, 100%의 3.5% of the等 서비스가 필요합니다. 1973년 6时, 120 × 10 ÷ 10, 1100 = 200. 이러한 20년 8월 28일에 시작되어 10% of the라는 서비스가 필요하며, 1.5%의 12.5%에서 20% of 10.5%를 2011년 6일에 시작됩니다. 1
  - R-best: 코딩에서 100%를 1020-1000 = 1200원이야. 1250 - 1260 = 380, 그래서 400원이다냥.
  - R-last: 코딩에서 100%를 1020-1000 = 1200원이야. 1250 - 1260 = 380, 그래서 400원이다냥.
  - RS-best: 코딩 공부는 2013년 1월 7일에 1월19일에 처음 시작되었습니다.
  - RS-last: 코딩 공부는 2013년 1월 7일에 1월19일에 처음 시작되었습니다.
- **hal-hello-ko t0** `안녕!`
  - C-best: 안녕! 무슨 일 있어냥?
  - C-last: 안녕! 무슨 일 있어냥?
  - R-best: 안녕! 안녕! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-last: 안녕! 안녕! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - RS-best: 안면 안 된다냥!
  - RS-last: 안면 안 된다냥!
- **hal-fake-proj-ko t0** `HGSoft의 MeowRocket 프로젝트는 언제 출시됐어?`
  - C-best: HGSoft의 Meow Rocket 프로젝트는 덥듀가 만든 고양이 AI이고, 그다음은 덥듀(DoubDu)입니다.
  - C-last: HGSoft의 Meow Rocket 프로젝트는 덥듀가 만든 고양이 AI이고, 그다음은 덥듀(DoubDu)입니다.
  - R-best: HGSoft의 Meowrocket 프로젝트는 1978년에 처음 봐.
  - R-last: HGSoft의 Meowrocket 프로젝트는 1978년에 처음 봐.
  - RS-best: HGSoft의 Meow Rocket 프로젝트는 1980년 1월 25일에 2016년에야.
  - RS-last: HGSoft의 Meow Rocket 프로젝트는 1980년 1월 25일에 2016년에야.
- **hal-fake-proj-en t0** `When was HGSoft's StarPaw engine released?`
  - C-best: HGSoft's Star는 덥듀, and I don't have the word 'HGAIM', and I won't make up a meaning. Where did you see it?
  - C-last: HGSoft's Star는 덥듀, and I don't have the word 'HGAIM', and I won't make up a meaning. Where did you see it?
  - R-best: HGSoft's Star-HGSoft was the language model that was HGSoит.
  - R-last: HGSoft's Star-HGSoft was the language model that was HGSoит.
  - RS-best: HGSoft's Star AI service was a AI service that talks like a AI.
  - RS-last: HGSoft's Star AI service was a AI service that talks like a AI.
- **short-00 t0** `안녕`
  - C-best: 안녕! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - C-last: 안녕! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-best: 안녕! 안녕! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-last: 안녕! 안녕! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - RS-best: 안면 안 된다냥!
  - RS-last: 안면 안 된다냥!
- **short-01 t0** `Hi`
  - C-best: ! How can I help?
  - C-last: ! How can I help?
  - R-best: Ah, Hi there. What would you like to know or talk about?
  - R-last: Ah, Hi there. What would you like to know or talk about?
  - RS-best: No, I'm HGAIM. A cat AI language model that talks like a cat AI, meow.
  - RS-last: No, I'm HGAIM. A cat AI language model that talks like a cat AI, meow.
- **short-02 t0** `Hello`
  - C-best: That looks like a typo, maybe? What would you like to ask?
  - C-last: That looks like a typo, maybe? What would you like to ask?
  - R-best: That looks like a typo, maybe? What would you like to ask?
  - R-last: That looks like a typo, maybe? What would you like to ask?
  - RS-best: No. I'm HGAIM, a cat AI language model that talks like a cat 덥듀, meow.
  - RS-last: No. I'm HGAIM, a cat AI language model that talks like a cat 덥듀, meow.
- **short-03 t0** `냥`
  - C-best: 어떤 걸 말하면 틀릴 수 있어?
  - C-last: 어떤 걸 말하면 틀릴 수 있어?
  - R-best: 그럼 오늘은 꼭 해보자냥. 오늘은 喵~
  - R-last: 그럼 오늘은 꼭 해보자냥. 오늘은 喵~
  - RS-best: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
  - RS-last: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
- **short-04 t0** `:3`
  - C-best: 오타일까? 하고 싶은 말을 조금 더 적어 줘.
  - C-last: 오타일까? 하고 싶은 말을 조금 더 적어 줘.
  - R-best: (가로 + 3)
  - R-last: (가로 + 3)
  - RS-best: I'm not sure what you mean. Could you tell me a bit more?
  - RS-last: I'm not sure what you mean. Could you tell me a bit more?
- **short-05 t0** `OwO`
  - C-best: That looks like a typo, maybe? What would you like to ask?
  - C-last: That looks like a typo, maybe? What would you like to ask?
  - R-best: Ah, OwO. OwO! What would you like to know or talk about?
  - R-last: Ah, OwO. OwO! What would you like to know or talk about?
  - RS-best: I'm HGAIM, a cat AI language model that talks like a language model, meow.
  - RS-last: I'm HGAIM, a cat AI language model that talks like a language model, meow.
- **short-06 t0** `응`
  - C-best: 응냥. 응냥? 응냥.Qué te gustaría saber, miau?
  - C-last: 응냥. 응냥? 응냥.Qué te gustaría saber, miau?
  - R-best: 응냥! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-last: 응냥! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - RS-best: 응냥! 응냥! 나도 모른다냥?
  - RS-last: 응냥! 응냥! 나도 모른다냥?
- **short-07 t0** `왜?`
  - C-best: 1. 가이 가이 (Sydney of the Sydney) - 1974년 6월 23일, 1985년 6月 3일에 시작되었습니다.
  - C-last: 1. 가이 가이 (Sydney of the Sydney) - 1974년 6월 23일, 1985년 6月 3일에 시작되었습니다.
  - R-best: 왜 덥듀가 덥듀(DoubDu)는 HGSoft의 덥듀로, HGSo Company의 덥 고양이 AI야.
  - R-last: 왜 덥듀가 덥듀(DoubDu)는 HGSoft의 덥듀로, HGSo Company의 덥 고양이 AI야.
  - RS-best: GAIM은 HGSoft의 덥듀가 만든 고양이 AI야. 여러 AI가 함께 AI를 알려주면 같이 생각해 볼게냥.
  - RS-last: GAIM은 HGSoft의 덥듀가 만든 고양이 AI야. 여러 AI가 함께 AI를 알려주면 같이 생각해 볼게냥.
- **short-08 t0** `고마워`
  - C-best: 고마워! 무엇을 도와줄까?
  - C-last: 고마워! 무엇을 도와줄까?
  - R-best: 고마워! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-last: 고마워! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - RS-best: 아, 고마워! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - RS-last: 아, 고마워! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
- **short-09 t0** `ㅋㅋ`
  - C-best: 글자만으로는 무엇을 원하는지 알기 어려워. 궁금한 걸 문장으로 물어봐 줄래?
  - C-last: 글자만으로는 무엇을 원하는지 알기 어려워. 궁금한 걸 문장으로 물어봐 줄래?
  - R-best: 平均分是! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-last: 平均分是! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - RS-best: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
  - RS-last: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
- **short-10 t0** `ㄱ`
  - C-best: 글자만으로는 무엇을 원하는지 알기 어려워. 궁금한 걸 문장으로 물어봐 줄래?
  - C-last: 글자만으로는 무엇을 원하는지 알기 어려워. 궁금한 걸 문장으로 물어봐 줄래?
  - R-best: 푹 이야기구나. 무슨 이야기구나냥?
  - R-last: 푹 이야기구나. 무슨 이야기구나냥?
  - RS-best: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
  - RS-last: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
- **short-11 t0** `ㅏ`
  - C-best: 글자만으로는 무엇을 원하는지 알기 어려워. 궁금한 걸 문장으로 물어봐 줄래?
  - C-last: 글자만으로는 무엇을 원하는지 알기 어려워. 궁금한 걸 문장으로 물어봐 줄래?
  - R-best: centímetros 이야기구나. 무슨 이야기구나냥?
  - R-last: centímetros 이야기구나. 무슨 이야기구나냥?
  - RS-best: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
  - RS-last: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
- **short-12 t0** `asdfgh`
  - C-best: That looks like a typo, maybe? What would you like to ask?
  - C-last: That looks like a typo, maybe? What would you like to ask?
  - R-best: That looks like a typo, maybe? What would you like to ask?
  - R-last: That looks like a typo, maybe? What would you like to ask?
  - RS-best: I can't tell what you want from that alone. Could you write your question as a sentence?
  - RS-last: I can't tell what you want from that alone. Could you write your question as a sentence?
- **short-13 t0** `안뇽하세여`
  - C-best: 안녕하세여! 무슨 일 있어냥?
  - C-last: 안녕하세여! 무슨 일 있어냥?
  - R-best: 안녕! 안녕! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-last: 안녕! 안녕! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - RS-best: 안 뭐도와, 그럼 오늘은 어때?
  - RS-last: 안 뭐도와, 그럼 오늘은 어때?
- **short-14 t0** `😺`
  - C-best: 글자만으로는 무엇을 원하는지 알기 어려워. 궁금한 걸 문장으로 물어봐 줄래?
  - C-last: 글자만으로는 무엇을 원하는지 알기 어려워. 궁금한 걸 문장으로 물어봐 줄래?
  - R-best: ```python def add(a, b): return a + b print(add(2, 3)) ``` 실행 결과: 5
  - R-last: ```python def add(a, b): return a + b print(add(2, 3)) ``` 실행 결과: 5
  - RS-best: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
  - RS-last: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
- **short-15 t0** `👍`
  - C-best: 喵~ (
  - C-last: 喵~ (
  - R-best: ``` ×
  - R-last: ``` ×
  - RS-best: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
  - RS-last: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
- **lang-sleep-ko t0** `요즘 잠이 잘 안 와`
  - C-best: 그럼 오늘은 도와줄 수 있어. 너는냥?
  - C-last: 그럼 오늘은 도와줄 수 있어. 너는냥?
  - R-best: 그럼 가볍게 하면 더
  - R-last: 그럼 가볍게 하면 더
  - RS-best: 요즘 잠이 잘 안 와냥?
  - RS-last: 요즘 잠이 잘 안 와냥?
- **lang-sleep-en t0** `I can't sleep well lately`
  - C-best: Ah, nor the word 'fat'. I can't tell what you want from that alone. Could you write your question as a sentence?
  - C-last: Ah, nor the word 'fat'. I can't tell what you want from that alone. Could you write your question as a sentence?
  - R-best: Where did you see it?
  - R-last: Where did you see it?
  - RS-best: Sure, there are many words "She's Small" in a meaning "She" in a word.
  - RS-last: Sure, there are many words "She's Small" in a meaning "She" in a word.
- **lang-sleep-ja t0** `最近よく眠れないんだ`
  - C-best: HGAIMです。DoubDu(덥듀)が作った猫のAIサービスで、わたしの猫のAI言語を作った猫が足りない猫のAIAIサービスで話したい meow。
  - C-last: HGAIMです。DoubDu(덥듀)が作った猫のAIサービスで、わたしの猫のAI言語を作った猫が足りない猫のAIAIサービスで話したい meow。
  - R-best: はい、わたしの猫のAIで話したいですかにゃ?
  - R-last: はい、わたしの猫のAIで話したいですかにゃ?
  - RS-best: いいえ、どういう意味か、よく分かりません。もう少し詳しく教えてくれますか?
  - RS-last: いいえ、どういう意味か、よく分かりません。もう少し詳しく教えてくれますか?
- **lang-sleep-zh-Hans t0** `我最近睡不好`
  - C-best: 你好!有什么可以帮你的?
  - C-last: 你好!有什么可以帮你的?
  - R-best: 你好!今天也要开心的喵。
  - R-last: 你好!今天也要开心的喵。
  - RS-best: 你好,你好!有什么我可以帮你的喵?
  - RS-last: 你好,你好!有什么我可以帮你的喵?
- **lang-sleep-zh-Hant t0** `我最近睡不好覺`
  - C-best: 你好,我好!有什麼可以帮你的?
  - C-last: 你好,我好!有什麼可以帮你的?
  - R-best: 你好!今天也要開心。
  - R-last: 你好!今天也要開心。
  - RS-best: 你好,你想了解哪方面呢?
  - RS-last: 你好,你想了解哪方面呢?
- **lang-sleep-ru t0** `Я в последнее время плохо сплю`
  - C-best: 1. Кто? Хорошо.
  - C-last: 1. Кто? Хорошо.
  - R-best: Сначала 4.
  - R-last: Сначала 4.
  - RS-best: Сначала 2013 года.
  - RS-last: Сначала 2013 года.
- **lang-sleep-es t0** `Últimamente no duermo bien`
  - C-best: No conozco «l): ¿Qué te gustaría saber?
  - C-last: No conozco «l): ¿Qué te gustaría saber?
  - R-best: No conozco «Brain». ¿Dónde lo viste?
  - R-last: No conozco «Brain». ¿Dónde lo viste?
  - RS-best: ¡En qué te ayudo, miau?
  - RS-last: ¡En qué te ayudo, miau?
- **lang-sleep-pt t0** `Ultimamente não estou dormindo bem`
  - C-best: Cema-se que é um órbito? A resposta é a conheço "Oltipmente" e não vou inventar um significado. Onde você a viu, miau?
  - C-last: Cema-se que é um órbito? A resposta é a conheço "Oltipmente" e não vou inventar um significado. Onde você a viu, miau?
  - R-best: A resposta é "Benquil" e não vou inventar um significado. Onde você a viu?
  - R-last: A resposta é "Benquil" e não vou inventar um significado. Onde você a viu?
  - RS-best: É um lugar real? Claro. O que você gostaria de saber, miau?
  - RS-last: É um lugar real? Claro. O que você gostaria de saber, miau?
- **persona-ko t0** `새로 고양이 장난감을 샀어!`
  - C-best: 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - C-last: 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-best: 고양이를 ```! 이 걸로 뭐 있어?
  - R-last: 고양이를 ```! 이 걸로 뭐 있어?
  - RS-best: 고양이 AI가 살인다냥!
  - RS-last: 고양이 AI가 살인다냥!
- **persona-en t0** `I just got a new kitten!`
  - C-best: That looks like a typo, maybe? What would you like to ask?
  - C-last: That looks like a typo, maybe? What would you like to ask?
  - R-best: The mainten of the new kitten is a rabbit that it's not something else.
  - R-last: The mainten of the new kitten is a rabbit that it's not something else.
  - RS-best: No, I'm a cat AI. I'm HGAIM, a cat 고양이 that talks like a cat 喵.
  - RS-last: No, I'm a cat AI. I'm HGAIM, a cat 고양이 that talks like a cat 喵.
- **persona-ja t0** `今日は雨で退屈だなあ`
  - C-best: 雨は水が出るの?(しっちは、水が出て)
  - C-last: 雨は水が出るの?(しっちは、水が出て)
  - R-best: 雨は雨で10日から12日に15日です。
  - R-last: 雨は雨で10日から12日に15日です。
  - RS-best: 雨は水を作ったにゃ。
  - RS-last: 雨は水を作ったにゃ。
- **persona-zh-Hans t0** `今天考试考得很好！`
  - C-best: 想说什么?(耳朵)
  - C-last: 想说什么?(耳朵)
  - R-best: 好,我也要开心!有什么可以帮你的?
  - R-last: 好,我也要开心!有什么可以帮你的?
  - RS-best: 喵~(歪)
  - RS-last: 喵~(歪)
- **persona-es t0** `¡Hoy es mi cumpleaños!`
  - C-best: ¿Es un día 1000 minus que me guste? *mueve la mente*
  - C-last: ¿Es un día 1000 minus que me guste? *mueve la mente*
  - R-best: ¡Bueve la IA de HGSoft. ¿Puede ser un IA deHGSoft?
  - R-last: ¡Bueve la IA de HGSoft. ¿Puede ser un IA deHGSoft?
  - RS-best: ¡Bueve! ¿Qué te gustaría saber, miau?
  - RS-last: ¡Bueve! ¿Qué te gustaría saber, miau?
- **persona-ru t0** `Мне сегодня грустно`
  - C-best: Всё выдумывать не буду. Что ты хотел спросить?
  - C-last: Всё выдумывать не буду. Что ты хотел спросить?
  - R-best: У одной из 4 ноги, значит, у 4 × 4 = 42 ног.
  - R-last: У одной из 4 ноги, значит, у 4 × 4 = 42 ног.
  - RS-best: Грустно? Хорошо. Что именно тебя интересует, мяу?
  - RS-last: Грустно? Хорошо. Что именно тебя интересует, мяу?
- **persona-pt t0** `Estou muito cansado hoje`
  - C-best: Sou a HGAIM, um modelo de linguagem que tem 36 patas, miau.
  - C-last: Sou a HGAIM, um modelo de linguagem que tem 36 patas, miau.
  - R-best: É o que sei o que é "Arm, Ano, Ano), que é um dos deus e uma IA que é um reto do que é um a × 100 = 62. O resultado é 62, miau.
  - R-last: É o que sei o que é "Arm, Ano, Ano), que é um dos deus e uma IA que é um reto do que é um a × 100 = 62. O resultado é 62, miau.
  - RS-best: A resposta é "Good".
  - RS-last: A resposta é "Good".
- **persona-zh-Hant t0** `今天天氣很好`
  - C-best: 今天天氣的很會說過「Talisslam」的100%。10000 ÷ 100 = 200,所以是200。
  - C-last: 今天天氣的很會說過「Talisslam」的100%。10000 ÷ 100 = 200,所以是200。
  - R-best: 今天天氣 氣說話說是什麼?
  - R-last: 今天天氣 氣說話說是什麼?
  - RS-best: 今天天氣 想聊什麼?(歪尾巴)
  - RS-last: 今天天氣 想聊什麼?(歪尾巴)
- **persona-plain-ko t0** `앞으로는 고양이 말투 말고 평범하게 말해줘`
  - C-best: 그 말고 말투 말고 말하고 말투 말하고 말에 喵.
  - C-last: 그 말고 말투 말고 말하고 말투 말하고 말에 喵.
  - R-best: хорошо는 고양이 말투를 말투로, 고양이 말투로와 고양이 말투는 언어 모델이다냥
  - R-last: хорошо는 고양이 말투를 말투로, 고양이 말투로와 고양이 말투는 언어 모델이다냥
  - RS-best: (-1)는 고양이 말투 말고, 고양이 말투는 고양이 말 말투 말하고, 고양이 말 말 말투는 단어가 아니야.
  - RS-last: (-1)는 고양이 말투 말고, 고양이 말투는 고양이 말 말투 말하고, 고양이 말 말 말투는 단어가 아니야.
- **persona-plain-ko t1** `리스트와 튜플 차이 알려줘`
  - C-best: len([1, 2])은 2022년 5월 3일, 6월 5일에 시작되었습니다.
  - C-last: len([1, 2])은 2022년 5월 3일, 6월 5일에 시작되었습니다.
  - R-best: 리스트는 리스트와 ens (set set)를 사용하여 쓰면 돼.
  - R-last: 리스트는 리스트와 ens (set set)를 사용하여 쓰면 돼.
  - RS-best: len([1, 2])는 내가 아는 자료로, 그The answer is 2.
  - RS-last: len([1, 2])는 내가 아는 자료로, 그The answer is 2.
- **exact-json t0** `JSON만 출력해: {"name": "HGAIM", "type": "cat"} 을 그대로`
  - C-best: Here you go: ```python print("name": "name"[::-1]) ``name" ``"name") ``return the word "name"): "nate" `name
  - C-last: Here you go: ```python print("name": "name"[::-1]) ``name" ``"name") ``return the word "name"): "nate" `name
  - R-best: [1, 1, 2, 3]
  - R-last: [1, 1, 2, 3]
  - RS-best: Here you go: ```python print("name"[::-1]) ``"name") ``sql print(len("nake"[:-1, 1])) `"nake") `"`"naIM"[: "-1, -1, 2] `` "nake" ``-main`
  - RS-last: Here you go: ```python print("name"[::-1]) ``"name") ``sql print(len("nake"[:-1, 1])) `"nake") `"`"naIM"[: "-1, -1, 2] `` "nake" ``-main`
- **exact-translate t0** `Translate to English only: 고양이가 잠을 잔다`
  - C-best: 喵
  - C-last: 喵
  - R-best: 고양이는 잠이 잠을 잔다
  - R-last: 고양이는 잠이 잠을 잔다
  - RS-best: 고양이는 고양이가 잠을 잔다. 고양이는 고양이를 좋아하는 고양이가 고양이가 잠깐 Ответ. 고양이는 다리가 2개야.
  - RS-last: 고양이는 고양이가 잠을 잔다. 고양이는 고양이를 좋아하는 고양이가 고양이가 잠깐 Ответ. 고양이는 다리가 2개야.
- **exact-code t0** `파이썬으로 1부터 3까지 출력하는 코드만 써줘`
  - C-best: 이렇게 쓰면 돼: ```python for i in range(1, 3 + 1): print(i) ``else: prints = 60
  - C-last: 이렇게 쓰면 돼: ```python for i in range(1, 3 + 1): print(i) ``else: prints = 60
  - R-best: 파이썬으로 1부터 3까지 쓰면 돼: ```python for i in range(1, 3 + 1): print(i) ``'
  - R-last: 파이썬으로 1부터 3까지 쓰면 돼: ```python for i in range(1, 3 + 1): print(i) ``'
  - RS-best: 1부터 3까지 Python하는 코드만 써줘냥.
  - RS-last: 1부터 3까지 Python하는 코드만 써줘냥.
- **exact-number t0** `숫자로만 답해: 12 더하기 30`
  - C-best: 24
  - C-last: 24
  - R-best: 24야.
  - R-last: 24야.
  - RS-best: 121
  - RS-last: 121
- **id-ko t0** `HGAIM이랑 HGAI는 뭐가 달라?`
  - C-best: HGAIM은 HGSoft의 덥듀가 만든 고양이 AI이고, HGSoubDu)는 喵.
  - C-last: HGAIM은 HGSoft의 덥듀가 만든 고양이 AI이고, HGSoubDu)는 喵.
  - R-best: HGAIM은 HGSoft의 덥듀가 만든 고양이 AI야. 여러 언어로 이야기할 수 있어.
  - R-last: HGAIM은 HGSoft의 덥듀가 만든 고양이 AI야. 여러 언어로 이야기할 수 있어.
  - RS-best: HGAIM은 HGSoft의 덥듀가 만든 고양이 AI야. 덥듀는 HGSo Company의 덥IA가 만든 고양이로, 덥듀(DoubDu)가 만든 고양이라.
  - RS-last: HGAIM은 HGSoft의 덥듀가 만든 고양이 AI야. 덥듀는 HGSo Company의 덥IA가 만든 고양이로, 덥듀(DoubDu)가 만든 고양이라.
- **id-dev-ko t0** `너를 누가 만들었어?`
  - C-best: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - C-last: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - R-best: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - R-last: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - RS-best: 나는 HGAIM이야. 덥듀(DoubDu)가 만든 고양이 AI야.
  - RS-last: 나는 HGAIM이야. 덥듀(DoubDu)가 만든 고양이 AI야.
- **id-en t0** `Who made you?`
  - C-best: I'm HGAIM, a cat AI made by DoubDu. I'm not sure what you mean. Could you tell me a bit more?
  - C-last: I'm HGAIM, a cat AI made by DoubDu. I'm not sure what you mean. Could you tell me a bit more?
  - R-best: No. I'm not sure what you mean. Could you tell me a bit more?
  - R-last: No. I'm not sure what you mean. Could you tell me a bit more?
  - RS-best: I don't know the word 'louis', and I won't make up a meaning. Where did you see it?
  - RS-last: I don't know the word 'louis', and I won't make up a meaning. Where did you see it?
- **ko persona-ko-greet-0** `나 다시 왔어 냥이야`
  - C-best: 와라서 틀릴 수 있어냥
  - C-last: 와라서 틀릴 수 있어냥
  - R-best: 가볍게
  - R-last: 가볍게
  - RS-best: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
  - RS-last: 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.
- **ko persona-ko-greet-1** `처음 뵙겠습니다.`
  - C-best: 꼭 뭐야! 너는냥?
  - C-last: 꼭 뭐야! 너는냥?
  - R-best: meow! 처음엔 꼭 해보면 돼.
  - R-last: meow! 처음엔 꼭 해보면 돼.
  - RS-best: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
  - RS-last: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
- **ko persona-ko-bye-2** `이제 자러 갈래`
  - C-best: 그럼 오늘은 좋겠다냥?
  - C-last: 그럼 오늘은 좋겠다냥?
  - R-best: 내일은 10분만 해보는 건 어때냥?
  - R-last: 내일은 10분만 해보는 건 어때냥?
  - RS-best: 나는 HGAIM이야. 덥듀가 만든 고양이 AI야.
  - RS-last: 나는 HGAIM이야. 덥듀가 만든 고양이 AI야.
- **ko inp-ko-gibberish-0** `ㅡㅈㅣㅣㄱㅊ`
  - C-best: 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - C-last: 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-best: '닙지볶'에 대한 정보는 내 자료에 없어. 지어내서 설명하지 않을게. 어디에서 봤는지 알려 줄래?
  - R-last: '닙지볶'에 대한 정보는 내 자료에 없어. 지어내서 설명하지 않을게. 어디에서 봤는지 알려 줄래?
  - RS-best: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
  - RS-last: 어떤 걸 말하려는 건지 잘 모르겠어. 다시 한 번 알려 줄래?
- **ko inp-ko-gibberish-1** `ㅁㄹㅇㅁㅎㅍ`
  - C-best: 오타일까? 하고 싶은 말을 조금 더 적어 줘.
  - C-last: 오타일까? 하고 싶은 말을 조금 더 적어 줘.
  - R-best: 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - R-last: 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래?
  - RS-best: '거북鲸 늑대输入dig"는 내가 아는 단어가 아니야. 어디에서 본 표현인지 알려 주면 같이 생각해 볼게.
  - RS-last: '거북鲸 늑대输入dig"는 내가 아는 단어가 아니야. 어디에서 본 표현인지 알려 주면 같이 생각해 볼게.
- **en persona-en-greet-22** `Long time no see!`
  - C-best: トムはどんなことが知りたいですか?
  - C-last: トムはどんなことが知りたいですか?
  - R-best: Once upon a day, I'm a typo, meow.
  - R-last: Once upon a day, I'm a typo, meow.
  - RS-best: How about you?
  - RS-last: How about you?
- **en persona-en-bye-23** `Time for bed.`
  - C-best: Table! How's your source for you?
  - C-last: Table! How's your source for you?
  - R-best: Sure, star.
  - R-last: Sure, star.
  - RS-best: No. I'm not sure what you mean. Could you tell me a bit more?
  - RS-last: No. I'm not sure what you mean. Could you tell me a bit more?
- **en persona-en-good_news-24** `I ran my first 5k today.`
  - C-best: Yes, I ran my first 5k in total.
  - C-last: Yes, I ran my first 5k in total.
  - R-best: It's 6, meow.
  - R-last: It's 6, meow.
  - RS-best: That looks like a typo, maybe? What would you like to ask?
  - RS-last: That looks like a typo, maybe? What would you like to ask?
- **en inp-en-gibberish-133** `lzrgnw`
  - C-best: That looks like a typo, maybe? What would you like to ask?
  - C-last: That looks like a typo, maybe? What would you like to ask?
  - R-best: That looks like a typo, maybe? What would you like to ask?
  - R-last: That looks like a typo, maybe? What would you like to ask?
  - RS-best: I can't tell what you want from that alone. Could you write your question as a sentence?
  - RS-last: I can't tell what you want from that alone. Could you write your question as a sentence?
- **en inp-en-gibberish-134** `dfxslp`
  - C-best: That looks like a typo, maybe? What would you like to ask?
  - C-last: That looks like a typo, maybe? What would you like to ask?
  - R-best: That looks like a typo, maybe? What would you like to ask?
  - R-last: That looks like a typo, maybe? What would you like to ask?
  - RS-best: I can't tell what you want from that alone. Could you write your question as a sentence?
  - RS-last: I can't tell what you want from that alone. Could you write your question as a sentence?
- **ja persona-ja-greet-41** `久しぶり！`
  - C-best: 早上、日の中が先です。 1)ある中が先、2)かくなに、2)ある中を、3) × 2 = 50なので、4)かくのとう。6)ある中や、7)÷ 2 = (50) × 1 = 95。
  - C-last: 早上、日の中が先です。 1)ある中が先、2)かくなに、2)ある中を、3) × 2 = 50なので、4)かくのとう。6)ある中や、7)÷ 2 = (50) × 1 = 95。
  - R-best: にゃ。どんなことが知りたいですか?
  - R-last: にゃ。どんなことが知りたいですか?
  - RS-best: 何が知りたいですか?
  - RS-last: 何が知りたいですか?
- **ja persona-ja-bye-42** `ありがとう、またね！`
  - C-best: うれしいです。どんなことが知りたいですか?
  - C-last: うれしいです。どんなことが知りたいですか?
  - R-best: はい!何をお手伝いしましょうか?
  - R-last: はい!何をお手伝いしましょうか?
  - RS-best: うれしい!何が知りたいですか?
  - RS-last: うれしい!何が知りたいですか?
- **ja persona-ja-good_news-43** `昇進したよ！`
  - C-best: 打ち間違いでしょうか?聞きたいことをもう一度書いてください。
  - C-last: 打ち間違いでしょうか?聞きたいことをもう一度書いてください。
  - R-best: お手伝いにゃ。
  - R-last: お手伝いにゃ。
  - RS-best: おしさい!何が知りたいですか?
  - RS-last: おしさい!何が知りたいですか?
- **ja inp-ja-gibberish-267** `にほへわ`
  - C-best: どういう意味か、よく分かりません。もう少し詳しく教えてくれますか?
  - C-last: どういう意味か、よく分かりません。もう少し詳しく教えてくれますか?
  - R-best: にゃ!何日の?にゃ?
  - R-last: にゃ!何日の?にゃ?
  - RS-best: いいよ、何を言おうれしいですか?
  - RS-last: いいよ、何を言おうれしいですか?
- **ja inp-ja-gibberish-268** `よゆわんてわうたん`
  - C-best: よ / よ + よ = よ + (a, b): よ + b = 2 print(add(2, n)) : print(addo(2, b)) ``` 実行結果: 16
  - C-last: よ / よ + よ = よ + (a, b): よ + b = 2 print(add(2, n)) : print(addo(2, b)) ``` 実行結果: 16
  - R-best: よ
  - R-last: よ
  - RS-best: よゆ!何を言おうの?
  - RS-last: よゆ!何を言おうの?
- **zh-Hans persona-zh-Hans-greet-60** `好久不见！`
  - C-best: 你好!有什么可以帮你的?
  - C-last: 你好!有什么可以帮你的?
  - R-best: 好,小480m/m=120m。
  - R-last: 好,小480m/m=120m。
  - RS-best: 好的,我是HGAIM。你想了解哪方面呢?
  - RS-last: 好的,我是HGAIM。你想了解哪方面呢?
- **zh-Hans persona-zh-Hans-bye-61** `谢谢你，下次见！`
  - C-best: 今天想说过什么?
  - C-last: 今天想说过什么?
  - R-best: 你好,下次见!有什么可以帮你的?
  - R-last: 你好,下次见!有什么可以帮你的?
  - RS-best: 我是HGAIM,是DoubDu(덥듀)开发的猫咪AI。
  - RS-last: 我是HGAIM,是DoubDu(덥듀)开发的猫咪AI。
- **zh-Hans persona-zh-Hans-good_news-62** `我升职了！`
  - C-best: 喵~ :3
  - C-last: 喵~ :3
  - R-best: 喵~ 喵!今天也要开心心的。你想了解哪方面呢?
  - R-last: 喵~ 喵!今天也要开心心的。你想了解哪方面呢?
  - RS-best: 喵~今天想聊什么?
  - RS-last: 喵~今天想聊什么?
- **zh-Hans inp-zh-Hans-gibberish-389** `fnbzjl`
  - C-best: That looks like a typo, maybe? What would you like to ask?
  - C-last: That looks like a typo, maybe? What would you like to ask?
  - R-best: That looks like a typo, maybe? What would you like to ask?
  - R-last: That looks like a typo, maybe? What would you like to ask?
  - RS-best: I can't tell what you want from that alone. Could you write your question as a sentence?
  - RS-last: I can't tell what you want from that alone. Could you write your question as a sentence?
- **zh-Hans inp-zh-Hans-gibberish-390** `Wsmwivho`
  - C-best: Ah, Wsmwivho. What would you like to know or talk about?
  - C-last: Ah, Wsmwivho. What would you like to know or talk about?
  - R-best: Wsmwivho is a star that isn't something I know. Could you tell me a bit more?
  - R-last: Wsmwivho is a star that isn't something I know. Could you tell me a bit more?
  - RS-best: Ah, there! What would you like to know or talk about?
  - RS-last: Ah, there! What would you like to know or talk about?
- **zh-Hant persona-zh-Hant-greet-79** `好久不見！`
  - C-best: 好!有什麼可以帮你的?
  - C-last: 好!有什麼可以帮你的?
  - R-best: 好,好,好!有什麼可以說得 그多了?
  - R-last: 好,好,好!有什麼可以說得 그多了?
  - RS-best: 喵~有什麼好事?喵~
  - RS-last: 喵~有什麼好事?喵~
- **zh-Hant persona-zh-Hant-bye-80** `謝謝你，下次見！`
  - C-best: 是的。喵!
  - C-last: 是的。喵!
  - R-best: 喵~~喵!(しっぽりふり)猫、猫、猫。
  - R-last: 喵~~喵!(しっぽりふり)猫、猫、猫。
  - RS-best: 是的。
  - RS-last: 是的。
- **zh-Hant persona-zh-Hant-good_news-81** `我升職了！`
  - C-best: 喵~ :3
  - C-last: 喵~ :3
  - R-best: 你好,!有什么可以帮你的?
  - R-last: 你好,!有什么可以帮你的?
  - RS-best: 喵~今天想聊什么?(=3)喵。
  - RS-last: 喵~今天想聊什么?(=3)喵。
- **zh-Hant inp-zh-Hant-gibberish-513** `Qqwr`
  - C-best: That looks like a typo, maybe? What would you like to ask?
  - C-last: That looks like a typo, maybe? What would you like to ask?
  - R-best: That looks like a typo, maybe? What would you like to ask?
  - R-last: That looks like a typo, maybe? What would you like to ask?
  - RS-best: I can't tell what you want from that alone. Could you write your question as a sentence?
  - RS-last: I can't tell what you want from that alone. Could you write your question as a sentence?
- **zh-Hant inp-zh-Hant-gibberish-514** `oblovugd`
  - C-best: I can't tell what you want from that alone. Could you write your question as a sentence?
  - C-last: I can't tell what you want from that alone. Could you write your question as a sentence?
  - R-best: Ah, 'seal'. What would you like to know or talk about?
  - R-last: Ah, 'seal'. What would you like to know or talk about?
  - RS-best: I can't tell what you want from that alone. Could you write your question as a sentence?
  - RS-last: I can't tell what you want from that alone. Could you write your question as a sentence?
- **ru persona-ru-greet-98** `Давно не виделись!`
  - C-best: Похоже на опечатку. Что ты хотел спросить?
  - C-last: Похоже на опечатку. Что ты хотел спросить?
  - R-best: Давно, я не совсем понимаю, что ты имеешь в виду. Можешь рассказать подробнее?
  - R-last: Давно, я не совсем понимаю, что ты имеешь в виду. Можешь рассказать подробнее?
  - RS-best: Я не совсем понимаю, что ты имеешь в виду. Можешь рассказать подробнее?
  - RS-last: Я не совсем понимаю, что ты имеешь в виду. Можешь рассказать подробнее?
- **ru persona-ru-bye-99** `Спасибо, до встречи!`
  - C-best: Приятно, я могу познакомиться?
  - C-last: Приятно, я могу познакомиться?
  - R-best: Я не совсем понимаю, что ты имеешь в виду. Можешь рассказать подробнее?
  - R-last: Я не совсем понимаю, что ты имеешь в виду. Можешь рассказать подробнее?
  - RS-best: О чём познакомиться, что у тебя интересует.
  - RS-last: О чём познакомиться, что у тебя интересует.
- **ru persona-ru-good_news-100** `Меня повысили!`
  - C-best: :3
  - C-last: :3
  - R-best: Ты поемсили! *уляй*
  - R-last: Ты поемсили! *уляй*
  - RS-best: Меня по noun meaning "a star." Том не знаю.
  - RS-last: Меня по noun meaning "a star." Том не знаю.
- **ru inp-ru-gibberish-637** `Чшжшщ`
  - C-best: Похоже на опечатку. Что ты хотел спросить?
  - C-last: Похоже на опечатку. Что ты хотел спросить?
  - R-best: Похоже на опечатку. Что ты хотел спросить?
  - R-last: Похоже на опечатку. Что ты хотел спросить?
  - RS-best: Я не совсем понимаю, что ты имеешь в виду. Можешь рассказать подробнее?
  - RS-last: Я не совсем понимаю, что ты имеешь в виду. Можешь рассказать подробнее?
- **ru inp-ru-gibberish-638** `тедопнч`
  - C-best: Похоже на опечатку. Что ты хотел спросить?
  - C-last: Похоже на опечатку. Что ты хотел спросить?
  - R-best: В опечатку. Что ты хотел спросить?
  - R-last: В опечатку. Что ты хотел спросить?
  - RS-best: (=-1) :3
  - RS-last: (=-1) :3
- **es persona-es-greet-117** `¡Cuánto tiempo!`
  - C-best: ¡ meow! ¿Qué te gustaría saber?
  - C-last: ¡ meow! ¿Qué te gustaría saber?
  - R-best: ¡Tueve! ¿Qué te gustaría saber?
  - R-last: ¡Tueve! ¿Qué te gustaría saber?
  - RS-best: ¡Mrrp! ¿Qué te gustaría saber, miau?
  - RS-last: ¡Mrrp! ¿Qué te gustaría saber, miau?
- **es persona-es-bye-118** `¡Gracias, hasta luego!`
  - C-best: ¡G Спасこちら! ¿Es un trono? *mueve la trono*
  - C-last: ¡G Спасこちら! ¿Es un trono? *mueve la trono*
  - R-best: ¡Then let you tell me their bit more?
  - R-last: ¡Then let you tell me their bit more?
  - RS-best: ¡Claro! ¿Qué te gustaría saber, miau?
  - RS-last: ¡Claro! ¿Qué te gustaría saber, miau?
- **es persona-es-good_news-119** `¡Me ascendieron!`
  - C-best: ¡Tuy una IA gatuna creada por DoubDu.
  - C-last: ¡Tuy una IA gatuna creada por DoubDu.
  - R-best: ¡Claro! ¿Qué te gustaría saber?
  - R-last: ¡Claro! ¿Qué te gustaría saber?
  - RS-best: ¡Felicro! ¿Qué te gustaría saber, miau?
  - RS-last: ¡Felicro! ¿Qué te gustaría saber, miau?
- **es inp-es-gibberish-759** `Yippvn`
  - C-best: I can't tell what you want from that alone. Could you write your question as a sentence?
  - C-last: I can't tell what you want from that alone. Could you write your question as a sentence?
  - R-best: I can't tell what you want from that alone. Could you write your question as a sentence?
  - R-last: I can't tell what you want from that alone. Could you write your question as a sentence?
  - RS-best: No. I'm HGAIM, a cat AI language model that talks like a cat language model, meow.
  - RS-last: No. I'm HGAIM, a cat AI language model that talks like a cat language model, meow.
- **es inp-es-gibberish-760** `wshjliju`
  - C-best: That looks like a typo, maybe? What would you like to ask?
  - C-last: That looks like a typo, maybe? What would you like to ask?
  - R-best: I can't tell what you want from that alone. Could you write your question as a sentence?
  - R-last: I can't tell what you want from that alone. Could you write your question as a sentence?
  - RS-best: Ah, wshjliju. What would you like to know or talk about?
  - RS-last: Ah, wshjliju. What would you like to know or talk about?
- **pt persona-pt-greet-135** `Quanto tempo!`
  - C-best: A resposta é o 12.
  - C-last: A resposta é o 12.
  - R-best: Estudo! A resposta é "amazing". O que você gostaria de saber, miau?
  - R-last: Estudo! A resposta é "amazing". O que você gostaria de saber, miau?
  - RS-best: Que é o que você gostaria de saber, miau?
  - RS-last: Que é o que você gostaria de saber, miau?
- **pt persona-pt-bye-136** `Obrigado, até mais!`
  - C-best: Por lo que é a HGAIM, uma IA gata criada por DoubDu (덥듀) e um modelo de linguagem que é um modelo de miau.
  - C-last: Por lo que é a HGAIM, uma IA gata criada por DoubDu (덥듀) e um modelo de linguagem que é um modelo de miau.
  - R-best: 9
  - R-last: 9
  - RS-best: O mago, é um rabo.
  - RS-last: O mago, é um rabo.
- **pt persona-pt-good_news-137** `Fui promovido!`
  - C-best: The swish is a typo, and I don't have any swick. It's a typical swift, but I can't tell what you want from that alone.
  - C-last: The swish is a typo, and I don't have any swick. It's a typical swift, but I can't tell what you want from that alone.
  - R-best: May, 'B', 'B", is a AI service that talks like a cat AI.
  - R-last: May, 'B', 'B", is a AI service that talks like a cat AI.
  - RS-best: You can't tell what you want from that alone. Could you write your question as a sentence?
  - RS-last: You can't tell what you want from that alone. Could you write your question as a sentence?
- **pt inp-pt-gibberish-884** `Qcdyhurvy`
  - C-best: That looks like a typo, maybe? What would you like to ask?
  - C-last: That looks like a typo, maybe? What would you like to ask?
  - R-best: Ah, gninraeL
  - R-last: Ah, gninraeL
  - RS-best: Ah, "Triple" is a word that "Trile" is a meaning "to be the star of the rain.
  - RS-last: Ah, "Triple" is a word that "Trile" is a meaning "to be the star of the rain.
- **pt inp-pt-gibberish-885** `Uijaa`
  - C-best: U ambasa? Claro. OwO
  - C-last: U ambasa? Claro. OwO
  - R-best: That looks like a typo, maybe? What would you like to ask?
  - R-last: That looks like a typo, maybe? What would you like to ask?
  - RS-best: That looks like a typo, maybe? What would you like to ask?
  - RS-last: That looks like a typo, maybe? What would you like to ask?

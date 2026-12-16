# n300, all (paper campaigns)

Measured: median over repetitions. Paper: the paper's campaign at the same core count (the paper's tables give ε_sync at 56 cores, the rest at 16). Difference = (measured − paper) / paper. DVFS: the firmware lowered VCORE (> 15 mV) or AICLK in one of the parameter's points.

| parameter | unit | cores | measured | paper | difference | operating point |
|---|---|---|---|---|---|---|
| $\varepsilon_{\mathrm{sync}}$ | nJ | 16 | -1.85 | -1.85 | +0.0 % |  |
| $\varepsilon_{\mathrm{unpack}}$ | pJ | 16 | 31.1 | 31.1 | +0.0 % |  |
| $\varepsilon_{\mathrm{pack}}$ | pJ | 16 | 26.9 | 26.9 | +0.0 % |  |
| $\varepsilon_{\mathrm{abs}}$ | pJ | 16 | 29.0 | 29.0 | +0.0 % |  |
| $\varepsilon_{\mathrm{relu}}$ | pJ | 16 | 35.7 | 35.7 | +0.0 % |  |
| $\varepsilon_{\mathrm{gelu}}$ | pJ | 16 | 44.4 | 44.4 | +0.0 % |  |
| $\varepsilon_{\mathrm{gelu\_acc}}$ | pJ | 16 | 606 | 606 | +0.0 % |  |
| $\varepsilon_{\mathrm{square}}$ | pJ | 16 | 47.2 | 47.2 | +0.0 % |  |
| $\varepsilon_{\mathrm{tanh}}$ | pJ | 16 | 114 | 114 | +0.0 % |  |
| $\varepsilon_{\mathrm{recip}}$ | pJ | 16 | 125 | 125 | +0.0 % |  |
| $\varepsilon_{\mathrm{exp}}$ | pJ | 16 | 161 | 161 | +0.0 % |  |
| $\varepsilon_{\mathrm{log}}$ | pJ | 16 | 146 | 146 | +0.0 % |  |
| $\varepsilon_{\mathrm{sqrt}}$ | pJ | 16 | 224 | 224 | +0.0 % |  |
| $\varepsilon_{\mathrm{sigmoid}}$ | pJ | 16 | 316 | 316 | +0.0 % |  |
| $\varepsilon_{\mathrm{silu}}$ | pJ | 16 | 333 | 333 | +0.0 % |  |
| $\varepsilon_{\mathrm{tc\_bf16\_u16}}$ | pJ | 16 | 11.8 | 11.8 | +0.0 % |  |
| $\varepsilon_{\mathrm{add}}$ | pJ | 16 | 51.3 | 51.3 | +0.0 % |  |
| $\varepsilon_{\mathrm{sub}}$ | pJ | 16 | 52.0 | 52.0 | +0.0 % |  |
| $\varepsilon_{\mathrm{mul}}$ | pJ | 16 | 93.6 | 93.6 | +0.0 % |  |
| $\varepsilon_{\mathrm{badd\_row}}$ | pJ | 16 | 48.2 | 48.2 | +0.0 % |  |
| $\varepsilon_{\mathrm{badd\_col}}$ | pJ | 16 | 45.7 | 45.7 | +0.0 % |  |
| $\varepsilon_{\mathrm{badd\_scal}}$ | pJ | 16 | 34.6 | 34.6 | +0.0 % |  |
| $\varepsilon_{\mathrm{bmul\_row}}$ | pJ | 16 | 80.7 | 80.7 | +0.0 % |  |
| $\varepsilon_{\mathrm{bmul\_col}}$ | pJ | 16 | 86.2 | 86.2 | +0.0 % |  |
| $\varepsilon_{\mathrm{bmul\_scal}}$ | pJ | 16 | 71.0 | 71.0 | +0.0 % |  |
| $\varepsilon_{\mathrm{rsum\_row}}$ | pJ | 16 | 133 | 133 | +0.0 % |  |
| $\varepsilon_{\mathrm{rsum\_col}}$ | pJ | 16 | 55.4 | 55.4 | +0.0 % |  |
| $\varepsilon_{\mathrm{rsum\_scal}}$ | pJ | 16 | 74.6 | 74.6 | +0.0 % |  |
| $\varepsilon_{\mathrm{rmax\_row}}$ | pJ | 16 | 42.7 | 42.7 | +0.0 % |  |
| $\varepsilon_{\mathrm{transpose}}$ | pJ | 16 | 30.2 | 30.2 | +0.0 % |  |
| $\varepsilon_{\mathrm{MAC}}$ LoFi | pJ | 16 | 2.62 | 2.62 | +0.0 % |  |
| $\varepsilon_{\mathrm{MAC}}$ HiFi2 | pJ | 16 | 4.17 | 4.17 | +0.0 % |  |
| $\varepsilon_{\mathrm{MAC}}$ HiFi3 | pJ | 16 | 5.39 | 5.39 | +0.0 % |  |
| $\varepsilon_{\mathrm{MAC}}$ HiFi4 | pJ | 16 | 6.51 | 6.51 | +0.0 % |  |
| $t_{\mathrm{unpack}}$ | ns | 16 | 37.8 | 37.8 | +0.0 % |  |
| $t_{\mathrm{pack}}$ | ns | 16 | 64.6 | 64.6 | +0.0 % |  |
| $t_{\mathrm{sync}}$ | ns | 16 | 21.3 | 21.3 | +0.0 % |  |
| $t_{\mathrm{abs}}$ | ns | 16 | 135 | 135 | +0.0 % |  |
| $t_{\mathrm{relu}}$ | ns | 16 | 174 | 174 | +0.0 % |  |
| $t_{\mathrm{gelu}}$ | ns | 16 | 234 | 234 | +0.0 % |  |
| $t_{\mathrm{gelu\_acc}}$ | ns | 16 | 2785 | — | — |  |
| $t_{\mathrm{square}}$ | ns | 16 | 300 | 300 | +0.0 % |  |
| $t_{\mathrm{tanh}}$ | ns | 16 | 520 | 520 | +0.0 % |  |
| $t_{\mathrm{recip}}$ | ns | 16 | 563 | 563 | +0.0 % |  |
| $t_{\mathrm{exp}}$ | ns | 16 | 684 | 684 | +0.0 % |  |
| $t_{\mathrm{log}}$ | ns | 16 | 893 | 893 | +0.0 % |  |
| $t_{\mathrm{sqrt}}$ | ns | 16 | 1089 | 1089 | +0.0 % |  |
| $t_{\mathrm{sigmoid}}$ | ns | 16 | 1486 | 1486 | +0.0 % |  |
| $t_{\mathrm{silu}}$ | ns | 16 | 1551 | 1551 | +0.0 % |  |
| $t_{\mathrm{tc\_bf16\_u16}}$ | ns | 16 | 79.9 | 79.9 | +0.0 % |  |
| $t_{\mathrm{add}}$ | ns | 16 | 68.8 | 68.8 | +0.0 % |  |
| $t_{\mathrm{sub}}$ | ns | 16 | 68.7 | 68.7 | +0.0 % |  |
| $t_{\mathrm{mul}}$ | ns | 16 | 84.0 | 84.0 | +0.0 % |  |
| $t_{\mathrm{badd\_row}}$ | ns | 16 | 68.8 | 68.8 | +0.0 % |  |
| $t_{\mathrm{badd\_col}}$ | ns | 16 | 51.4 | 51.4 | +0.0 % |  |
| $t_{\mathrm{badd\_scal}}$ | ns | 16 | 44.5 | 44.5 | +0.0 % |  |
| $t_{\mathrm{bmul\_row}}$ | ns | 16 | 84.0 | 84.0 | +0.0 % |  |
| $t_{\mathrm{bmul\_col}}$ | ns | 16 | 86.0 | 86.0 | +0.0 % |  |
| $t_{\mathrm{bmul\_scal}}$ | ns | 16 | 85.2 | 85.2 | +0.0 % |  |
| $t_{\mathrm{rsum\_row}}$ | ns | 16 | 68.0 | 68.0 | +0.0 % |  |
| $t_{\mathrm{rsum\_col}}$ | ns | 16 | 85.2 | 85.2 | +0.0 % |  |
| $t_{\mathrm{rsum\_scal}}$ | ns | 16 | 177 | 177 | +0.0 % |  |
| $t_{\mathrm{rmax\_row}}$ | ns | 16 | 113 | 113 | +0.0 % |  |
| $t_{\mathrm{transpose}}$ | ns | 16 | 38.1 | 38.1 | +0.0 % |  |
| $t_{\mathrm{inner}}$ LoFi | ns | 16 | 68.0 | 68.0 | +0.0 % |  |
| $t_{\mathrm{inner}}$ HiFi2 | ns | 16 | 68.1 | 68.1 | +0.0 % |  |
| $t_{\mathrm{inner}}$ HiFi3 | ns | 16 | 67.9 | 67.9 | +0.0 % |  |
| $t_{\mathrm{inner}}$ HiFi4 | ns | 16 | 68.8 | 68.8 | +0.0 % |  |

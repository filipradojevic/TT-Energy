# p100a, all (paper campaigns)

Measured: median over repetitions. Paper: the paper's campaign at the same core count (the paper's tables give ε_sync at 56 cores, the rest at 16). Difference = (measured − paper) / paper. DVFS: the firmware lowered VCORE (> 15 mV) or AICLK in one of the parameter's points.

| parameter | unit | cores | measured | paper | difference | operating point |
|---|---|---|---|---|---|---|
| $\varepsilon_{\mathrm{sync}}$ | nJ | 16 | -0.56 | -0.56 | +0.0 % |  |
| $\varepsilon_{\mathrm{unpack}}$ | pJ | 16 | 10.3 | 10.3 | +0.0 % |  |
| $\varepsilon_{\mathrm{pack}}$ | pJ | 16 | 4.74 | 4.74 | +0.0 % |  |
| $\varepsilon_{\mathrm{abs}}$ | pJ | 16 | 5.17 | 5.17 | +0.0 % |  |
| $\varepsilon_{\mathrm{relu}}$ | pJ | 16 | 5.07 | 5.07 | +0.0 % |  |
| $\varepsilon_{\mathrm{gelu}}$ | pJ | 16 | 12.3 | 12.3 | +0.0 % |  |
| $\varepsilon_{\mathrm{gelu\_acc}}$ | pJ | 16 | 159 | 159 | +0.0 % |  |
| $\varepsilon_{\mathrm{square}}$ | pJ | 16 | 14.2 | 14.2 | +0.0 % |  |
| $\varepsilon_{\mathrm{tanh}}$ | pJ | 16 | 31.5 | 31.5 | +0.0 % |  |
| $\varepsilon_{\mathrm{recip}}$ | pJ | 16 | 23.7 | 23.7 | +0.0 % |  |
| $\varepsilon_{\mathrm{exp}}$ | pJ | 16 | 44.1 | 44.1 | +0.0 % |  |
| $\varepsilon_{\mathrm{log}}$ | pJ | 16 | 44.7 | 44.7 | +0.0 % |  |
| $\varepsilon_{\mathrm{sqrt}}$ | pJ | 16 | 55.7 | 55.7 | +0.0 % |  |
| $\varepsilon_{\mathrm{sigmoid}}$ | pJ | 16 | 71.7 | 71.7 | +0.0 % |  |
| $\varepsilon_{\mathrm{silu}}$ | pJ | 16 | 73.8 | 73.8 | +0.0 % |  |
| $\varepsilon_{\mathrm{tc\_bf16\_u16}}$ | pJ | 16 | 6.12 | 6.12 | +0.0 % |  |
| $\varepsilon_{\mathrm{add}}$ | pJ | 16 | 17.7 | 17.7 | +0.0 % |  |
| $\varepsilon_{\mathrm{sub}}$ | pJ | 16 | 17.4 | 17.4 | +0.0 % |  |
| $\varepsilon_{\mathrm{mul}}$ | pJ | 16 | 32.6 | 32.6 | +0.0 % |  |
| $\varepsilon_{\mathrm{badd\_row}}$ | pJ | 16 | 16.7 | 16.7 | +0.0 % |  |
| $\varepsilon_{\mathrm{badd\_col}}$ | pJ | 16 | 15.8 | 15.8 | +0.0 % |  |
| $\varepsilon_{\mathrm{badd\_scal}}$ | pJ | 16 | 13.1 | 13.1 | +0.0 % |  |
| $\varepsilon_{\mathrm{bmul\_row}}$ | pJ | 16 | 27.3 | 27.3 | +0.0 % |  |
| $\varepsilon_{\mathrm{bmul\_col}}$ | pJ | 16 | 29.6 | 29.6 | +0.0 % |  |
| $\varepsilon_{\mathrm{bmul\_scal}}$ | pJ | 16 | 24.3 | 24.3 | +0.0 % |  |
| $\varepsilon_{\mathrm{rsum\_row}}$ | pJ | 16 | 47.4 | 47.4 | +0.0 % |  |
| $\varepsilon_{\mathrm{rsum\_col}}$ | pJ | 16 | 18.6 | 18.6 | +0.0 % |  |
| $\varepsilon_{\mathrm{rsum\_scal}}$ | pJ | 16 | 21.3 | 21.3 | +0.0 % |  |
| $\varepsilon_{\mathrm{rmax\_row}}$ | pJ | 16 | 15.2 | 15.2 | +0.0 % |  |
| $\varepsilon_{\mathrm{transpose}}$ | pJ | 16 | 10.5 | 10.5 | +0.0 % |  |
| $\varepsilon_{\mathrm{MAC}}$ LoFi | pJ | 16 | 0.96 | 0.96 | +0.0 % |  |
| $\varepsilon_{\mathrm{MAC}}$ HiFi2 | pJ | 16 | 1.50 | 1.50 | +0.0 % |  |
| $\varepsilon_{\mathrm{MAC}}$ HiFi3 | pJ | 16 | 1.95 | 1.95 | +0.0 % |  |
| $\varepsilon_{\mathrm{MAC}}$ HiFi4 | pJ | 16 | 2.40 | 2.40 | +0.0 % |  |
| $t_{\mathrm{unpack}}$ | ns | 16 | 27.0 | 27.0 | +0.0 % |  |
| $t_{\mathrm{pack}}$ | ns | 16 | 37.4 | 37.4 | +0.0 % |  |
| $t_{\mathrm{sync}}$ | ns | 16 | 13.9 | 13.9 | +0.0 % |  |
| $t_{\mathrm{abs}}$ | ns | 16 | 90.9 | 90.9 | +0.0 % |  |
| $t_{\mathrm{relu}}$ | ns | 16 | 114 | 114 | +0.0 % |  |
| $t_{\mathrm{gelu}}$ | ns | 16 | 139 | 139 | +0.0 % |  |
| $t_{\mathrm{gelu\_acc}}$ | ns | 16 | 1816 | — | — |  |
| $t_{\mathrm{square}}$ | ns | 16 | 187 | 187 | +0.0 % |  |
| $t_{\mathrm{tanh}}$ | ns | 16 | 372 | 372 | +0.0 % |  |
| $t_{\mathrm{recip}}$ | ns | 16 | 190 | 190 | +0.0 % |  |
| $t_{\mathrm{exp}}$ | ns | 16 | 416 | 416 | +0.0 % |  |
| $t_{\mathrm{log}}$ | ns | 16 | 641 | 641 | +0.0 % |  |
| $t_{\mathrm{sqrt}}$ | ns | 16 | 738 | 738 | +0.0 % |  |
| $t_{\mathrm{sigmoid}}$ | ns | 16 | 882 | 882 | +0.0 % |  |
| $t_{\mathrm{silu}}$ | ns | 16 | 930 | 930 | +0.0 % |  |
| $t_{\mathrm{tc\_bf16\_u16}}$ | ns | 16 | 50.5 | 50.5 | +0.0 % |  |
| $t_{\mathrm{add}}$ | ns | 16 | 26.8 | 26.8 | +0.0 % |  |
| $t_{\mathrm{sub}}$ | ns | 16 | 26.8 | 26.8 | +0.0 % |  |
| $t_{\mathrm{mul}}$ | ns | 16 | 61.2 | 61.2 | +0.0 % |  |
| $t_{\mathrm{badd\_row}}$ | ns | 16 | 26.8 | 26.8 | +0.0 % |  |
| $t_{\mathrm{badd\_col}}$ | ns | 16 | 26.8 | 26.8 | +0.0 % |  |
| $t_{\mathrm{badd\_scal}}$ | ns | 16 | 26.8 | 26.8 | +0.0 % |  |
| $t_{\mathrm{bmul\_row}}$ | ns | 16 | 61.2 | 61.2 | +0.0 % |  |
| $t_{\mathrm{bmul\_col}}$ | ns | 16 | 62.7 | 62.7 | +0.0 % |  |
| $t_{\mathrm{bmul\_scal}}$ | ns | 16 | 62.0 | 62.0 | +0.0 % |  |
| $t_{\mathrm{rsum\_row}}$ | ns | 16 | 36.5 | 36.5 | +0.0 % |  |
| $t_{\mathrm{rsum\_col}}$ | ns | 16 | 62.0 | 62.0 | +0.0 % |  |
| $t_{\mathrm{rsum\_scal}}$ | ns | 16 | 118 | 118 | +0.0 % |  |
| $t_{\mathrm{rmax\_row}}$ | ns | 16 | 81.7 | 81.7 | +0.0 % |  |
| $t_{\mathrm{transpose}}$ | ns | 16 | 27.5 | 27.5 | +0.0 % |  |
| $t_{\mathrm{inner}}$ LoFi | ns | 16 | 26.8 | 26.8 | +0.0 % |  |
| $t_{\mathrm{inner}}$ HiFi2 | ns | 16 | 26.8 | 26.8 | +0.0 % |  |
| $t_{\mathrm{inner}}$ HiFi3 | ns | 16 | 38.0 | 38.0 | +0.0 % |  |
| $t_{\mathrm{inner}}$ HiFi4 | ns | 16 | 50.0 | 50.0 | +0.0 % |  |

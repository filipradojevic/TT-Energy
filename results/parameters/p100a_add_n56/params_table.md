# p100a, add (paper campaigns)

Measured: median over repetitions. Paper: the paper's campaign at the same core count (the paper's tables give ε_sync at 56 cores, the rest at 16). Difference = (measured − paper) / paper. DVFS: the firmware lowered VCORE (> 15 mV) or AICLK in one of the parameter's points.

| parameter | unit | cores | measured | paper | difference | operating point |
|---|---|---|---|---|---|---|
| $\varepsilon_{\mathrm{sync}}$ | nJ | 56 | -0.01 | 0.00 | — |  |
| $\varepsilon_{\mathrm{unpack}}$ | pJ | 56 | 10.3 | 10.3 | +0.0 % |  |
| $\varepsilon_{\mathrm{pack}}$ | pJ | 56 | 4.95 | 4.95 | +0.0 % |  |
| $\varepsilon_{\mathrm{add}}$ | pJ | 56 | 17.3 | 17.3 | +0.0 % |  |
| $t_{\mathrm{unpack}}$ | ns | 56 | 27.3 | 28.2 | -3.3 % |  |
| $t_{\mathrm{pack}}$ | ns | 56 | 37.9 | 40.8 | -7.1 % |  |
| $t_{\mathrm{sync}}$ | ns | 56 | 13.4 | 15.6 | -14.2 % |  |
| $t_{\mathrm{add}}$ | ns | 56 | 26.8 | — | — |  |

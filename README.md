# Household Dynamics and Upfront Emissions in the Netherlands, 2025-2050

How much of the emissions from building new homes comes from smaller households, and how much from population growth?
This research project answers that question for the Netherlands with a national housing stock model.

## Background

Dutch households have grown much faster than the population. When households get smaller, the same number of people needs
more homes. More homes mean more construction, more materials and more emissions.

Earlier research shows that this effect matters. Liu et al. (2003) found that household numbers grew faster than population
worldwide. For the United States, Berrill et al. (2021) found that smaller households are among the main drivers of rising
residential emissions, after population growth. Dutch housing stock models exist (Yang et al. 2022), but they do not
separate the effect of household size on new construction. This project measures that effect.

It covers upfront emissions only: raw materials, transport to the factory and manufacturing (modules A1-A3).

## Research questions

**Main question.** How much of the A1-A3 emissions of new residential construction in the Netherlands, 2025-2050, can be
attributed to changes in private household size, compared with population growth?

1. How many new dwellings and how much new floor area are needed each year?
2. How much construction material does this require?
3. What embodied emissions result from this material demand?
4. What shares come from household size, population growth and the replacement of dwellings that leave the stock?

## Findings

**About one sixth (16%) of the emissions comes from smaller households. Population growth accounts for almost half (48%),
about three times as much.** The remaining 36% comes from replacing dwellings that are demolished or withdrawn from the stock.

| Driver, 2025-2049 | Additional dwellings | Emissions (Mt CO2e) | Share |
|---|---:|---:|---:|
| Population growth | 717,000 | 20.4 | 48% |
| Replacement | 531,000 | 15.1 | 36% |
| Smaller households | 246,000 | 7.0 | 16% |
| **Total** | **1,494,000** | **42.5** | **100%** |

### 1. Dwellings

The Netherlands needs 1.49 million additional dwellings in 2025-2049: 1.14 million new build and 0.36 million conversions.
The yearly need falls from about 97,000 to 43,000.

![Annual additional dwellings by scenario, 2025-2049](outputs/figures/nb04_additions.png)

*The yearly need more than halves in the reference scenario (S1). S1 follows the CBS forecast. S0 keeps population and
household size at their 2025 values, S2 keeps only household size constant, and S3 keeps only population constant.*

### 2. Materials

New build needs 279 Mt of material. Concrete makes up 68% of the mass.

### 3. Emissions

This material causes 42.5 Mt CO2e, or about 37 t per new-built dwelling. Concrete causes 43% of it.

![Cumulative emissions by material in S1, 2025-2049](outputs/figures/nb03_emissions_by_material.png)

*Concrete causes more than three times the emissions of any other material.*

### 4. Drivers

Population growth is the largest driver in total. Smaller households matter most in the near term: 88% of their effect
falls before 2035, because household size changes little after that.

![Emissions of new dwellings by driver, 2025-2049](outputs/figures/fig3_attribution.png)

*The household-size effect fades to almost zero, while replacement slowly grows.*

### How reliable are the results?

- Modelled new build in 2025 is 6% above the CBS figure.
- Emissions per m² fall within the Dutch benchmark range (DGBC & NIBE).
- Total emissions range from 29 to 66 Mt CO2e across the tests that fit Dutch demolition data.
- The household-size share runs from -14% to 32% at the bounds of the CBS 67% forecast interval. Population growth stays the
  larger driver in both cases.
- The share falls to about 10% if the growth in one-person households goes into apartments.

### What this means

Smaller households add to construction emissions even without population growth. The size of new homes strongly affects how
much they add.

## Methodology

The model is a stock-driven dynamic housing stock model with yearly steps.

1. **Dwellings needed.** The CBS household forecast sets the number of dwellings needed each year.
2. **Dwellings leaving the stock.** Demolition follows a Weibull survival curve, calibrated to CBS demolitions in 2020-2024.
   Other withdrawals, such as merged dwellings, follow the CBS average rate.
3. **Dwellings added.** Additions fill the gap between the dwellings needed and those that remain. CBS data split them into
   new build and conversions. Conversions need no new material.
4. **Materials.** New floor area is multiplied by the material intensities of Dutch dwellings, for 13 material groups.
5. **Emissions.** Each material is multiplied by its A1-A3 emission factor.
6. **Attribution.** Four scenarios separate the drivers, using a two-factor Shapley decomposition:

| Scenario | Population | Household size |
|---|---|---|
| S0 No change | fixed at 2025 | fixed at 2025 |
| S1 Reference | CBS forecast | CBS forecast |
| S2 Constant household size | CBS forecast | fixed at 2025 |
| S3 Constant population | fixed at 2025 | CBS forecast |

Eleven sensitivity tests show how the results respond to the main inputs.

**Data**

| Input | Source |
|---|---|
| Households, dwelling stock, construction, demolition, floor area | CBS StatLine (CC BY 4.0) |
| Material intensities | Van Oorschot et al. (2020) |
| Emission factors | ÖKOBAUDAT 2024-III |
| Weibull shape | Deetman et al. (2020) |

## Limitations

- **National average.** The model does not show differences between growing and shrinking regions, or between age groups.
- **Housing shortage.** The model assumes that the 2025 stock meets the need. Building to clear the current shortage is
  not included.
- **Dwelling lifetime.** The calibrated mean lifetime is 194 years, much longer than in the literature. The curve also places
  more demolitions in pre-1945 dwellings than CBS data suggest.
- **One dwelling type.** Every new dwelling has the same average size and materials, whoever lives in it.
- **Constant values.** Material use and emission factors stay the same to 2050, so emissions in later years are overstated.
- **Emission factors.** They describe German production. Two mixed material groups, 15% of the emissions, use an average of a
  low and a high factor.
- **Scope.** Transport to the site, construction, energy use, renovation and end of life are excluded.

## Repository

| Folder | Contents |
|---|---|
| `notebooks/` | Four notebooks, one per sub-question. Start here |
| `src/nhsm/` | Model code |
| `config/` | Assumptions and test values |
| `data/` | Input data and sources |
| `outputs/` | Result tables and figures |
| `tests/` | Automatic tests |

To run the model (Python 3.11 or newer):

```
pip install -r requirements.txt
python run.py
```

To open the notebooks, first register the kernel they use (only needed once):

```
python -m ipykernel install --user --name nhsm --display-name "Python 3.11 (nhsm)"
```

## References

- Berrill, P., Gillingham, K.T. & Hertwich, E.G. (2021). Drivers of change in US residential energy consumption and greenhouse gas emissions, 1990-2015. *Environmental Research Letters* 16, 034045.
- BMWSB & BBSR (2024). ÖKOBAUDAT, release 2024-III. https://www.oekobaudat.de
- CBS StatLine. Tables 86030NED, 86036NED, 82235NED, 82550NED and 81955NED. https://opendata.cbs.nl
- Deetman, S., Marinova, S., van der Voet, E., van Vuuren, D., Edelenbosch, O. & Heijungs, R. (2020). Modelling global material stocks and flows for residential and service sector buildings towards 2050. *Journal of Cleaner Production* 245, 118658.
- DGBC & NIBE. *Achtergrondrapport Paris Proof materiaalgebonden emissies*, v1.1.
- Liu, J., Daily, G.C., Ehrlich, P.R. & Luck, G.W. (2003). Effects of household dynamics on resource consumption and biodiversity. *Nature* 421, 530-533.
- Van Oorschot, J., van der Voet, E., van Straalen, V., Tunn, V. & Delahaye, R. (2020). *Voorraden in de maatschappij: de grondstoffenbasis voor een circulaire economie*, deel II. CML/CBS.
- Yang, X., Hu, M., Tukker, A., Zhang, C., Huo, T. & Steubing, B. (2022). A bottom-up dynamic building stock model for residential energy transition: a case study for the Netherlands. *Applied Energy* 306, 118060.

The notebooks list the sources used in each step.

## Author and licence

Monica S. Bonu. Code: MIT licence (see `LICENSE`). Data remain under the terms of their sources.

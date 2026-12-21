<!-- Gerado por scripts/gen-lineage-docs.py a partir de docs/lineage/decomp.toml. Não edite à mão. -->

# Mapa de dados: DECOMP → Novomodelo

Esta página mostra de onde vem cada arquivo e cada campo do caso Novomodelo que `convert decomp` escreve: qual arquivo do deck DECOMP, qual registro ou coluna, e que transformação é aplicada no caminho. Ela também lista o que o conversor ainda não converte, para que o trabalho pendente fique visível no mesmo lugar.

O conteúdo é gerado a partir de `docs/lineage/decomp.toml` por `scripts/gen-lineage-docs.py` e verificado pelos testes contra uma conversão real do deck de exemplo do repositório, de modo que a página não pode divergir do código sem quebrar a build.

**Como ler.** Nas matrizes, ● indica que o arquivo gerado (coluna) depende do arquivo do deck (linha). *(opcional)* marca um arquivo que o deck pode não trazer; a conversão prossegue sem ele. Nas tabelas de campos, a coluna Origem cita arquivo › registro › coluna do deck e a coluna Transformação diz o que o conversor faz com o valor. *Derivado* marca um valor de escrituração (ids, datas, ordem) calculado a partir do deck; *constante* um valor fixo que o conversor sempre escreve; *sempre nulo* um campo do Novomodelo que ainda não recebe informação do deck.

Salvo indicação, um registro de duas letras (`CT`, `UH`, `DP`, ...) é um registro do `dadger.rvN`.

## Visão geral

Uma matriz por diretório do caso. As linhas são os arquivos do deck (no DECOMP, também os registros do `dadger.rvN`); as colunas, os arquivos gerados. As seções seguintes detalham cada coluna.

### Raiz do caso

| Arquivo do deck | `config.json` | `stages.json` | `penalties.json` | `boundary_conditions.json` |
| --- | :-: | :-: | :-: | :-: |
| `dadger.rvN` › `AC` |  |  | ● | ● |
| `dadger.rvN` › `AR` |  | ● |  |  |
| `dadger.rvN` › `CD` |  |  | ● |  |
| `dadger.rvN` › `CT` |  |  |  | ● |
| `dadger.rvN` › `DF` |  |  |  | ● |
| `dadger.rvN` › `DP` |  | ● | ● | ● |
| `dadger.rvN` › `DT` |  | ● | ● | ● |
| `dadger.rvN` › `FC` |  | ● |  |  |
| `dadger.rvN` › `GP` | ● |  |  |  |
| `dadger.rvN` › `NI` | ● |  |  |  |
| `dadger.rvN` › `SB` |  |  | ● | ● |
| `dadger.rvN` › `TX` |  | ● |  |  |
| `dadger.rvN` › `UH` |  |  | ● | ● |
| `dadger.rvN` › `VI` |  | ● |  | ● |
| `dadger.rvN` › `VM` |  |  |  | ● |
| `vazoes.rvN` |  | ● |  | ● |
| `hidr.dat` |  |  | ● | ● |
| `dadgnl.rvN` › `GL` (opcional) |  | ● |  | ● |
| `dadgnl.rvN` › `GS` (opcional) |  | ● |  | ● |
| `dadgnl.rvN` › `NL` (opcional) |  | ● |  | ● |
| `dadgnl.rvN` › `TG` (opcional) |  | ● |  | ● |
| `cortesh.dat` (opcional) |  | ● |  | ● |

### `system/`

| Arquivo do deck | `buses.json` | `lines.json` | `thermals.json` | `hydros.json` | `hydro_production_models.json` | `hydro_geometry.parquet` | `hydro_energy_productivity.parquet` | `tailrace_curves.parquet` | `non_controllable_sources.json` | `pumping_stations.json` | `energy_contracts.json` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `dadger.rvN` › `AC` |  |  |  | ● | ● | ● | ● |  |  |  |  |
| `dadger.rvN` › `CD` | ● | ● |  |  |  |  |  |  |  |  |  |
| `dadger.rvN` › `CE` |  |  |  |  |  |  |  |  |  |  | ● |
| `dadger.rvN` › `CI` |  |  |  |  |  |  |  |  |  |  | ● |
| `dadger.rvN` › `CQ` |  |  |  | ● |  |  |  |  |  |  |  |
| `dadger.rvN` › `CT` | ● | ● | ● | ● | ● | ● | ● | ● | ● | ● | ● |
| `dadger.rvN` › `DF` |  |  |  | ● |  |  |  |  |  |  |  |
| `dadger.rvN` › `DP` | ● | ● | ● | ● | ● | ● | ● |  | ● | ● | ● |
| `dadger.rvN` › `DT` | ● | ● | ● | ● | ● | ● | ● |  | ● | ● | ● |
| `dadger.rvN` › `EV` |  |  |  | ● |  |  |  |  |  |  |  |
| `dadger.rvN` › `FD` |  |  |  | ● | ● |  |  |  |  |  |  |
| `dadger.rvN` › `FP` |  |  |  |  | ● |  |  |  |  |  |  |
| `dadger.rvN` › `HQ` |  |  |  | ● |  |  |  |  |  |  |  |
| `dadger.rvN` › `IA` |  | ● |  |  |  |  |  |  |  |  |  |
| `dadger.rvN` › `LQ` |  |  |  | ● |  |  |  |  |  |  |  |
| `dadger.rvN` › `MP` |  |  |  | ● | ● |  |  |  |  |  |  |
| `dadger.rvN` › `PQ` |  |  |  |  |  |  |  |  | ● |  |  |
| `dadger.rvN` › `RI` |  | ● |  |  |  |  |  |  |  |  |  |
| `dadger.rvN` › `SB` | ● | ● | ● | ● | ● | ● | ● | ● | ● | ● | ● |
| `dadger.rvN` › `UE` |  |  |  |  |  |  |  |  |  | ● |  |
| `dadger.rvN` › `UH` | ● | ● | ● | ● | ● | ● | ● | ● | ● | ● | ● |
| `dadger.rvN` › `VA` |  |  |  | ● |  |  |  |  |  |  |  |
| `dadger.rvN` › `VI` |  |  |  | ● |  |  |  |  |  |  |  |
| `dadger.rvN` › `VL` |  |  |  | ● |  |  |  |  |  |  |  |
| `dadger.rvN` › `VM` |  |  |  | ● |  |  |  |  |  |  |  |
| `dadger.rvN` › `VU` |  |  |  | ● |  |  |  |  |  |  |  |
| `vazoes.rvN` |  |  |  | ● | ● |  |  |  |  |  |  |
| `hidr.dat` |  | ● |  | ● | ● | ● | ● |  |  |  |  |
| `mlt.dat` (opcional) |  |  |  |  | ● |  |  |  |  |  |  |
| `dadgnl.rvN` › `GL` (opcional) |  |  | ● |  |  |  |  |  |  |  |  |
| `dadgnl.rvN` › `GS` (opcional) |  |  | ● |  |  |  |  |  |  |  |  |
| `dadgnl.rvN` › `NL` (opcional) |  |  | ● |  |  |  |  |  |  |  |  |
| `dadgnl.rvN` › `TG` (opcional) |  |  | ● |  |  |  |  |  |  |  |  |
| `renovaveis*` (opcional) |  |  |  |  |  |  |  |  | ● |  |  |
| `polinjus.csv` (opcional) |  |  |  | ● | ● |  |  | ● |  |  |  |
| `cortesh.dat` (opcional) |  |  | ● |  |  |  |  |  |  |  |  |

### `scenarios/`

| Arquivo do deck | `inflow_seasonal_stats.parquet` | `external_inflow_scenarios.parquet` | `load_seasonal_stats.parquet` | `load_factors.json` | `external_load_scenarios.parquet` | `non_controllable_stats.parquet` | `non_controllable_factors.json` | `external_ncs_scenarios.parquet` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `dadger.rvN` › `AC` |  | ● |  |  |  |  |  |  |
| `dadger.rvN` › `CT` | ● | ● | ● | ● | ● | ● | ● | ● |
| `dadger.rvN` › `CX` |  | ● |  |  |  |  |  |  |
| `dadger.rvN` › `DP` | ● | ● | ● | ● | ● | ● | ● | ● |
| `dadger.rvN` › `DT` | ● | ● | ● | ● | ● | ● | ● | ● |
| `dadger.rvN` › `PQ` |  |  |  |  |  | ● | ● | ● |
| `dadger.rvN` › `RI` |  |  | ● | ● | ● |  |  |  |
| `dadger.rvN` › `SB` | ● | ● | ● | ● | ● | ● | ● | ● |
| `dadger.rvN` › `UH` | ● | ● | ● | ● | ● | ● | ● | ● |
| `vazoes.rvN` |  | ● |  |  | ● |  |  | ● |
| `hidr.dat` |  | ● | ● | ● | ● |  |  |  |
| `renovaveis*` (opcional) |  |  |  |  |  | ● | ● | ● |
| `cortesh.dat` (opcional) |  | ● |  |  |  |  |  |  |

### `constraints/`

| Arquivo do deck | `hydro_bounds.parquet` | `hydro_unit_group_bounds.parquet` | `thermal_bounds.parquet` | `line_bounds.parquet` | `pumping_bounds.parquet` | `contract_bounds.parquet` | `penalty_overrides_bus_deficit.parquet` | `generic_constraints.json` | `generic_constraint_bounds.parquet` | `generic_parameters.json` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `dadger.rvN` › `AC` | ● | ● |  |  |  |  |  | ● | ● | ● |
| `dadger.rvN` › `CD` |  |  |  |  |  |  | ● | ● | ● |  |
| `dadger.rvN` › `CE` |  |  |  |  |  | ● |  | ● | ● |  |
| `dadger.rvN` › `CI` |  |  |  |  |  | ● |  | ● | ● |  |
| `dadger.rvN` › `CM` |  |  |  |  |  |  |  | ● | ● | ● |
| `dadger.rvN` › `CQ` | ● |  |  |  | ● |  |  | ● | ● | ● |
| `dadger.rvN` › `CT` | ● | ● | ● | ● | ● | ● |  | ● | ● |  |
| `dadger.rvN` › `CV` | ● |  |  |  |  |  |  | ● | ● | ● |
| `dadger.rvN` › `DF` | ● |  |  |  |  |  |  |  |  |  |
| `dadger.rvN` › `DP` | ● | ● | ● | ● | ● | ● | ● | ● | ● | ● |
| `dadger.rvN` › `DT` | ● | ● | ● | ● | ● | ● |  | ● | ● |  |
| `dadger.rvN` › `EZ` |  |  |  |  |  |  |  | ● |  | ● |
| `dadger.rvN` › `FD` | ● | ● |  |  |  |  |  | ● |  |  |
| `dadger.rvN` › `FE` |  |  |  |  |  |  |  | ● | ● | ● |
| `dadger.rvN` › `FI` | ● |  | ● |  |  |  |  | ● | ● | ● |
| `dadger.rvN` › `FT` | ● |  | ● |  |  |  |  | ● | ● | ● |
| `dadger.rvN` › `FU` | ● | ● | ● |  |  |  |  | ● | ● | ● |
| `dadger.rvN` › `HE` |  |  |  |  |  |  |  | ● | ● | ● |
| `dadger.rvN` › `HQ` | ● |  |  |  | ● |  |  | ● | ● |  |
| `dadger.rvN` › `HV` | ● |  |  |  |  |  |  | ● | ● |  |
| `dadger.rvN` › `IA` |  |  |  | ● |  |  |  | ● | ● |  |
| `dadger.rvN` › `LQ` | ● |  |  |  | ● |  |  | ● | ● |  |
| `dadger.rvN` › `LU` | ● | ● | ● |  |  |  |  | ● | ● |  |
| `dadger.rvN` › `LV` | ● |  |  |  |  |  |  | ● | ● |  |
| `dadger.rvN` › `MP` | ● | ● |  |  |  |  |  | ● |  |  |
| `dadger.rvN` › `PQ` |  |  |  |  |  |  |  | ● |  | ● |
| `dadger.rvN` › `RE` | ● | ● | ● |  |  |  |  | ● | ● |  |
| `dadger.rvN` › `RI` |  | ● |  | ● |  |  |  | ● | ● | ● |
| `dadger.rvN` › `RQ` | ● |  |  |  |  |  |  |  |  |  |
| `dadger.rvN` › `SB` | ● | ● | ● | ● | ● | ● |  | ● | ● | ● |
| `dadger.rvN` › `TI` | ● |  |  |  |  |  |  |  |  |  |
| `dadger.rvN` › `UE` |  |  |  |  | ● |  |  | ● | ● |  |
| `dadger.rvN` › `UH` | ● | ● | ● | ● | ● | ● |  | ● | ● | ● |
| `dadger.rvN` › `VE` | ● |  |  |  |  |  |  |  |  |  |
| `dadger.rvN` › `VM` | ● |  |  |  |  |  |  |  |  |  |
| `vazoes.rvN` | ● | ● |  |  |  |  |  |  |  |  |
| `hidr.dat` | ● | ● |  | ● |  |  |  | ● | ● | ● |
| `dadgnl.rvN` › `GL` (opcional) | ● |  | ● |  |  |  |  |  | ● |  |
| `dadgnl.rvN` › `TG` (opcional) | ● |  | ● |  |  |  |  | ● | ● |  |
| `renovaveis*` (opcional) |  |  |  |  |  |  |  | ● |  |  |
| `polinjus.csv` (opcional) | ● | ● |  |  |  |  |  |  |  |  |
| `lib_restricao-eletrica-especial*.csv` (opcional) |  |  |  |  |  |  |  | ● | ● | ● |

### `boundary/`

| Arquivo do deck | `boundary/` |
| --- | :-: |
| `dadger.rvN` › `AC` | ● |
| `dadger.rvN` › `CT` | ● |
| `dadger.rvN` › `CX` | ● |
| `dadger.rvN` › `DF` | ● |
| `dadger.rvN` › `DP` | ● |
| `dadger.rvN` › `DT` | ● |
| `dadger.rvN` › `FC` | ● |
| `dadger.rvN` › `SB` | ● |
| `dadger.rvN` › `UH` | ● |
| `dadger.rvN` › `VM` | ● |
| `vazoes.rvN` | ● |
| `hidr.dat` | ● |
| `dadgnl.rvN` › `GL` (opcional) | ● |
| `dadgnl.rvN` › `GS` (opcional) | ● |
| `dadgnl.rvN` › `TG` (opcional) | ● |
| `cortesh.dat` (opcional) | ● |
| `cortes*.dat` (opcional) | ● |

## Arquivos gerados

### `config.json`

**Lê:** `dadger.rvN` (`GP`, `NI`)  
**Quando:** sempre.  
**Esquema:** [config.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/config.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/config.py`

Critérios de parada (`GP` como gap relativo e `NI` como limite de iterações) e fontes externas de cenários; todo o restante é fixo.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `modeling.inflow_non_negativity.method` | — *(constante)* | Sempre `penalty`, diferente da conversão NEWAVE (`truncation`): uma correção sem limite, penalizada por `hydro.inflow_nonnegativity_cost`, eleva a afluência incremental no balanço hídrico. Sem limite, ela mantém factível a primeira passada forward (ainda sem cortes) diante de um piso de armazenamento rígido em estágio posterior, como uma meta de volume de HV de uma só usina, e não compromete a regra de parada por gap. |
| `simulation.enabled` | — *(constante)* | Sempre `true`: a simulação final é executada sobre a árvore explícita. |
| `simulation.selection.method` | — *(constante)* | Sempre `enumerated`: a simulação percorre cada caminho raiz-folha do grafo de nós com a probabilidade do próprio nó. |
| `simulation.cut_set` | — *(constante)* | Sempre `active`: a simulação usa os cortes ativos ao fim do treinamento. A conversão não ativa seleção de cortes, então todos os cortes gerados no treinamento estão ativos. |
| `training.scenario_source.inflow.scheme` | — *(constante)* | Sempre `external`: as vazões vêm da árvore explícita em `scenarios/external_inflow_scenarios.parquet`. |
| `training.scenario_source.load.scheme` | — *(constante)* | Sempre `external`: a carga determinística de `DP` é replicada em `scenarios/external_load_scenarios.parquet`. |
| `training.scenario_source.ncs.scheme` | — *(constante)* | Sempre `external`: a geração não controlável determinística é replicada em `scenarios/external_ncs_scenarios.parquet`. |
| `training.scenario_source.seed` | — *(constante)* | Sempre `0`. Com todas as classes externas e seleção enumerada nada é sorteado; o campo é exigido pelo esquema do Novomodelo e o valor é inerte. |
| `training.selection.method` | — *(constante)* | Sempre `enumerated`: o treinamento percorre o tronco determinístico e o leque terminal por completo. |
| `training.stopping_rules[].type` | — *(constante)* | Duas regras fixas, nesta ordem: `gap` (tolerância relativa) e `iteration_limit`. |
| `training.stopping_rules[].relative_tolerance` | `dadger.rvN` › `GP` › `gap` | O critério de convergência `GP` do deck, usado como gap relativo (`100 * (Zsup/Zinf - 1) <= GP`, com GP em percentual). O Novomodelo acrescenta por conta própria uma regra de estagnação de limites. |
| `training.stopping_rules[].limit` | `dadger.rvN` › `NI` › `iteracoes` | Número máximo de iterações de `NI`; `500` quando o campo está em branco. |

### `stages.json`

**Lê:** `dadger.rvN` (`DT`, `DP`, `TX`, `AR`, `FC`, `VI`), `dadgnl.rvN` (opcional) (`TG`, `GL`, `GS`, `NL`), `vazoes.rvN`, `cortesh.dat` (opcional)  
**Quando:** sempre.  
**Esquema:** [stages.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/stages.schema.json) · **Código:** `src/novomodelo_bridge/decomp/temporal.py`

Calendário operativo (semanas no 1º mês, estágios mensais nos meses seguintes) a partir de `DT` e das durações de patamar de `DP`; grafo de nós com tronco determinístico e leque terminal ponderado pelas probabilidades do arquivo de vazões; medida de risco de `AR`. Calendários pós-estudo, com ids que continuam os do estudo: térmico (`post_study_thermal_stages`, só com GNL), na grade semanal (sábados), que preenche as semanas já comandadas de `GL` após o fim do horizonte e depois espelha os estágios do estudo, e, num estudo só de estágios mensais, os meses civis seguintes ao horizonte, tantos quanto o maior `lag` de `NL`; hídrico (`post_study_water_stages`), um único estágio do fim do horizonte ao fim do mês civil quando o deck declara um tempo de viagem `VI`, sem enchimento. Um tempo de viagem maior que esse estágio aborta a conversão, citando a usina.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `policy_graph.type` | — *(constante)* | Sempre `finite_horizon`. |
| `policy_graph.annual_discount_rate` | `dadger.rvN` › `TX` › `taxa` | Taxa de desconto anual de `TX`, em percentual no deck, dividida por 100. |
| `policy_graph.nodes[].id` | `dadger.rvN` › `DP` › `estagio`, `vazoes.rvN` › `probabilidades · cenario` *(derivado)* | Id próprio do nó: os nós do tronco (estágios 0 a T-2) recebem `id` igual ao índice do estágio; os nós do leque terminal recebem `(T-1) + k`, com `k` o índice 0-based do cenário. |
| `policy_graph.nodes[].stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | Índice 0-based do estágio a que o nó pertence; todos os nós do leque apontam para o último estágio. |
| `policy_graph.nodes[].scenario_id` | `vazoes.rvN` › `probabilidades · cenario` *(derivado)* | Coluna da biblioteca externa de vazões que o nó lê: `0` em todo o tronco; `cenario - 1` em cada nó do leque terminal. |
| `policy_graph.nodes[].label` | — *(derivado)* | Rótulo `trunk-{estágio}` nos nós do tronco e `fan-{cenário}` nos nós do leque. |
| `policy_graph.transitions[].source_id` | — *(derivado)* | Nó de origem: cada nó do tronco liga-se ao seguinte; o último nó do tronco liga-se a todos os nós do leque. |
| `policy_graph.transitions[].target_id` | — *(derivado)* | Nó de destino da aresta, na ordem canônica dos sucessores. |
| `policy_graph.transitions[].probability` | `vazoes.rvN` › `probabilidades · probabilidade (estagio terminal)` | `1.0` nas arestas do tronco; nas arestas para o leque, a probabilidade de cada cenário do estágio terminal na tabela de probabilidades do arquivo de vazões (validadas como somando 1). O leque terminal é o único ponto de ramificação: o tronco pode ter qualquer número de meses, mas que ele seja de fato determinístico (uma abertura por estágio) é verificado contra o arquivo de vazões; um deck cuja árvore ramifica antes do último estágio é rejeitado, nunca achatado. |
| `season_definitions.cycle_type` | — *(constante)* | Sempre `monthly`. |
| `season_definitions.seasons[].id` | — *(constante)* | Doze estações fixas, ids 0 a 11 (janeiro = 0). |
| `season_definitions.seasons[].month_start` | — *(constante)* | Mês de início de cada estação, 1 a 12. |
| `season_definitions.seasons[].label` | — *(constante)* | Nome do mês em inglês (`January` … `December`), convenção compartilhada com a conversão NEWAVE. |
| `stages[].id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | `estagio - 1`; os estágios de `DP` devem ser contíguos a partir de 1. |
| `stages[].start_date` | `dadger.rvN` › `DT` › `dia, mes, ano`, `dadger.rvN` › `DP` › `duracao` *(derivado)* | Data de `DT` no primeiro estágio (obrigatoriamente um sábado); nos demais, a data final do estágio anterior. Cada estágio dura a soma das durações de patamar de `DP` convertida em dias inteiros. |
| `stages[].end_date` | `dadger.rvN` › `DT` › `dia, mes, ano`, `dadger.rvN` › `DP` › `duracao` *(derivado)* | Data de início mais a duração do estágio (exclusiva). O primeiro mês operativo é uma sequência de semanas de 168 h que o preenche até a borda do mês civil; cada mês seguinte é um estágio mensal que fecha na borda do mês civil. O primeiro estágio mensal começa na fronteira semanal dentro do mês (perde os dias já cobertos pela última semana do 1º mês); os seguintes são meses civis completos. O `NH = 168 − 24·Ndias` de uma semana de borda é só o peso de energia para acoplamento com o NEWAVE, não a duração em `DP`. |
| `stages[].season_id` | `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado)* | Estágios semanais recebem o mês da sexta-feira da primeira semana (data de `DT` + 6 dias) menos 1; cada estágio mensal recebe o mês do seu próprio início menos 1. |
| `stages[].blocks[].id` | `dadger.rvN` › `DP` › `numero_patamares` *(derivado)* | Índice 0-based do patamar dentro do estágio. |
| `stages[].blocks[].name` | `dadger.rvN` › `DP` › `numero_patamares` *(derivado)* | Nome canônico pelo número de patamares: `HEAVY`/`MEDIUM`/`LIGHT` para três, `HEAVY`/`LIGHT` para dois, `SINGLE` para um, `BLOCK_i` para outros valores. |
| `stages[].blocks[].hours` | `dadger.rvN` › `DP` › `duracao` | Duração em horas de cada patamar (`duracao_k`). As durações devem coincidir entre todos os submercados do mesmo estágio; o deck define uma única grade temporal. |
| `stages[].risk_measure` | `dadger.rvN` › `AR` › `estagio, lamb, alfa`, `cortesh.dat` › `alfa_cvar, lambda_cvar` | `expectation` quando não há registro `AR` ou quando λ/α não se resolvem a valores positivos; caso contrário um objeto `cvar` com `alpha`/`lambda`. λ/α em branco em `AR` são lidos do cabeçalho `cortesh.dat` (localizado pelo registro `FC NEWV21`); valores > 1 são tratados como percentuais. A medida é emitida uniformemente em todos os estágios, não apenas a partir do estágio de `AR`, porque colapsa em esperança no tronco determinístico. |
| `stages[].risk_measure.cvar.alpha` | `dadger.rvN` › `AR` › `alfa`, `cortesh.dat` › `alfa_cvar` *(condicional: somente quando o deck resolve um CVaR ativo via `AR` (ou `AR` com λ/α em branco e `cortesh.dat` com CVaR habilitado))* | Fração da cauda (α) do CVaR, mesma convenção do DECOMP; dividida por 100 quando declarada em percentual. |
| `stages[].risk_measure.cvar.lambda` | `dadger.rvN` › `AR` › `lamb`, `cortesh.dat` › `lambda_cvar` *(condicional: somente quando o deck resolve um CVaR ativo via `AR` (ou `AR` com λ/α em branco e `cortesh.dat` com CVaR habilitado))* | Peso de aversão a risco (λ) do CVaR; dividido por 100 quando declarado em percentual. |
| `stages[].state_variables.storage` | — *(constante)* | Sempre `true`: o armazenamento é variável de estado em todos os estágios. |
| `stages[].state_variables.inflow_lags` | — *(constante)* | Sempre `false`: o modelo de vazões é de ordem 0 e as defasagens só são precificadas pela FCF de fronteira, quando importada. |
| `post_study_thermal_stages[].id` | — *(derivado; condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado e um calendário `GS`, ou num estudo só de estágios mensais)* | Continua os ids de `stages[]`: o primeiro estágio pós-estudo tem o maior id do estudo mais 1, em ordem de data. Os estágios hídricos pós-estudo vêm depois dos térmicos. |
| `post_study_thermal_stages[].start_date` | `dadger.rvN` › `DT` › `dia, mes, ano`, `dadger.rvN` › `DP` › `duracao`, `dadgnl.rvN` › `GL` › `data_inicio` *(derivado; condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado e um calendário `GS`, ou num estudo só de estágios mensais)* | Começa no fim do horizonte do estudo: um stub até o sábado seguinte (se necessário), semanas de 168 h até o corte já comandado comum a todas as usinas (`data_inicio` da última semana `GL` mais uma semana, quando ela cai após o fim do horizonte; senão, o próprio fim do horizonte) e, a partir dele, um estágio espelhando cada estágio do estudo. Num estudo só de estágios mensais, o primeiro dia de cada mês civil após o horizonte. |
| `post_study_thermal_stages[].end_date` | `dadger.rvN` › `DP` › `duracao` *(derivado; condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado e um calendário `GS`, ou num estudo só de estágios mensais)* | Data de início mais as horas do estágio em dias inteiros (exclusiva): até o próximo sábado no stub; 168 h nas semanas, exceto a primeira semana espelhada quando o corte já comandado não é um sábado, que vai só até o sábado seguinte; no espelho do estágio mensal do estudo, até o fim do mês civil do próprio estágio espelhado (o primeiro dia do mês seguinte). Num estudo só de estágios mensais, o mês civil inteiro. O DECOMP dá a cada intervalo do `GS` 730,5 h divididas pelo número de intervalos do mês; o caso mantém as horas do calendário, e o aviso `decomp-gnl-post-study-interval-hours` lista os estágios com preço em que as duas diferem. |
| `post_study_water_stages[].id` | — *(derivado; condicional: somente quando o deck declara um tempo de viagem (uma usina operada com `VI` e arco de jusante))* | Continua os ids de `stages[]` e dos estágios térmicos pós-estudo, quando há: o maior id do estudo mais 1 sem calendário térmico. |
| `post_study_water_stages[].start_date` | `dadger.rvN` › `DT` › `dia, mes, ano`, `dadger.rvN` › `DP` › `duracao` *(derivado; condicional: somente quando o deck declara um tempo de viagem (uma usina operada com `VI` e arco de jusante))* | Fim do horizonte do estudo `H`: a data final (exclusiva) do último estágio operativo, a partir de `DT` e das durações de patamar de `DP`. É o início do único estágio hídrico. |
| `post_study_water_stages[].end_date` | `dadger.rvN` › `VI` › `duracao`, `dadger.rvN` › `DT` › `dia, mes, ano`, `dadger.rvN` › `DP` › `duracao` *(derivado; condicional: somente quando o deck declara um tempo de viagem (uma usina operada com `VI` e arco de jusante))* | O primeiro dia do mês civil seguinte ao do fim do horizonte `H` (exclusivo): o estágio dura os dias que restam nesse mês, o dia de `H` incluso; um horizonte que termina no dia 1º dá o mês inteiro, o mês de acoplamento do NEWAVE. Se o maior `VI.duracao` excede essas horas, a conversão falha citando a usina e as duas durações: o Novomodelo recusa um calendário hídrico mais curto que o maior tempo de viagem. |

### `penalties.json`

**Lê:** `dadger.rvN` (`CD`, `SB`, `UH`, `AC`, `DP`, `DT`), `hidr.dat`  
**Quando:** sempre.  
**Esquema:** [penalties.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/penalties.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/config.py`

Custo de déficit de `CD`, micro-penalidades fixas do DECOMP (vertimento, turbinamento, desvio e intercâmbio, valores padrão sem registro `PE`) e penalidades de folga hidráulicas no patamar rígido H = 850 × custo_déficit + 50 R$/MWh, o big-M do modelo de origem, escaladas pela produtibilidade equivalente máxima (ρ_max) das usinas operadas (zeros incluídos, 1,0 quando não há usina), calculadas do cadastro `hidr.dat` ancorado no volume inicial de `UH`.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `bus.deficit_segments[].cost` | `dadger.rvN` › `CD` › `custo` | O maior custo de déficit entre todas as curvas de `CD` de todos os submercados (cada curva deve ter um único custo, uniforme entre patamares de carga e estágios). Um deck sem nenhum registro `CD` interrompe a conversão, então o custo é sempre positivo. É o `MAX_CUSTO_DEFICIT` que ancora as penalidades hidráulicas abaixo. |
| `bus.deficit_segments[].depth_mw` | — *(sempre nulo)* | Sempre nulo: a curva global tem um único segmento, de profundidade ilimitada. As profundidades por curva, dadas pelo `limite_superior` de `CD`, ficam em `system/buses.json`. |
| `bus.excess_cost` | — *(constante)* | Micro-penalidade fixa `0.000355` R$/MWh (excesso de energia, manual do modelo de origem). |
| `hydro.spillage_cost` | — *(constante)* | Sempre 0.1 R$/hm³ × 0.0036 = 0.00036 R$/(m³/s·h): vertimento padrão do DECOMP, igual para todas as usinas, com e sem reservatório, sem fator de produtibilidade. |
| `hydro.turbined_cost` | — *(constante)* | Sempre 0.11 R$/hm³ × 0.0036 = 0.000396 R$/(m³/s·h): turbinamento padrão do DECOMP, igual para todas as usinas, sem fator de produtibilidade. |
| `hydro.diversion_cost` | — *(constante)* | Sempre 0, como no DECOMP: o registro PE (Manual do Usuário do DECOMP, seção 3.4.8.8) altera só as penalidades de vertimento, intercâmbio e desvios de água DA, sem penalidade para a vazão desviada QDES. |
| `hydro.storage_violation_below_cost` | `dadger.rvN` › `CD` › `custo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota … a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas, tipo_perda`, `dadger.rvN` › `UH` › `volume_inicial` *(derivado)* | `H × ρ_max × (1e6/3600)`, em R$/hm³: o patamar da folga de evaporação convertido a energia equivalente, com ρ_max a maior produtibilidade equivalente entre as usinas operadas. Não há `PENALID` no DECOMP; o valor é sempre derivado. |
| `hydro.filling_target_violation_cost` | `dadger.rvN` › `CD` › `custo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota … a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas, tipo_perda`, `dadger.rvN` › `UH` › `volume_inicial` *(derivado)* | `0.9 × custo_déficit × ρ_max × (1e6/3600)`, em R$/hm³. |
| `hydro.turbined_violation_below_cost` | `dadger.rvN` › `CD` › `custo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota … a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas, tipo_perda`, `dadger.rvN` › `UH` › `volume_inicial` *(derivado)* | `H × ρ_max` (folga de turbinamento mínimo, sem `PENALID` no DECOMP). |
| `hydro.outflow_violation_below_cost` | `dadger.rvN` › `CD` › `custo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota … a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas, tipo_perda`, `dadger.rvN` › `UH` › `volume_inicial` *(derivado)* | `H × ρ_max` (folga de vazão defluente mínima). |
| `hydro.outflow_violation_above_cost` | `dadger.rvN` › `CD` › `custo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota … a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas, tipo_perda`, `dadger.rvN` › `UH` › `volume_inicial` *(derivado)* | `H × ρ_max` (folga de vazão defluente máxima). |
| `hydro.generation_violation_below_cost` | `dadger.rvN` › `CD` › `custo` *(derivado)* | `H`, em R$/MWh (folga de geração mínima; domínio de energia, sem fator de produtibilidade). |
| `hydro.fpha_violation_cost` | `dadger.rvN` › `CD` › `custo` *(derivado)* | `1,01 × (custo_déficit + H)`, em R$/MWh, sem fator de produtibilidade: a folga da FPHA custa mais que um déficit somado à folga de geração mínima que gerar acima de um plano aliviaria. O manual do DECOMP não traz penalidade para essa folga. |
| `hydro.evaporation_violation_cost` | `dadger.rvN` › `CD` › `custo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota … a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas, tipo_perda`, `dadger.rvN` › `UH` › `volume_inicial` *(derivado)* | `H × ρ_max` (folga de evaporação). |
| `hydro.water_withdrawal_violation_cost` | `dadger.rvN` › `CD` › `custo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota … a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas, tipo_perda`, `dadger.rvN` › `UH` › `volume_inicial` *(derivado)* | `H × ρ_max` (folga de retirada de água para irrigação `TI`). |
| `hydro.inflow_nonnegativity_cost` | `dadger.rvN` › `CD` › `custo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota … a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas, tipo_perda`, `dadger.rvN` › `UH` › `volume_inicial` *(derivado)* | 10 × a maior das cinco folgas de vazão (defluência mínima e máxima, turbinamento mínimo, evaporação e retirada de água), em R$/(m³/s·h): a folga de vazão natural negativa cria água e por isso fica acima de toda folga de vazão que poderia substituir. |
| `line.exchange_cost` | — *(constante)* | Sempre 0.0001 R$/MWh, o intercâmbio padrão do DECOMP entre submercados reais. Linhas que tocam uma barra fictícia levam a metade em `system/lines.json`. |
| `non_controllable_source.curtailment_cost` | — *(constante)* | Fixo em `0` R$/MWh (corte de geração não controlável), no lugar do `0.000344` do modelo de origem, para o corte ser a saída de sobra mais barata. |

### `boundary_conditions.json`

**Lê:** `dadger.rvN` (`UH`, `SB`, `CT`, `AC`, `DP`, `DT`, `VI`, `VM`, `DF`), `hidr.dat`, `dadgnl.rvN` (opcional) (`TG`, `GL`, `GS`, `NL`), `cortesh.dat` (opcional), `vazoes.rvN`  
**Quando:** sempre.  
**Esquema:** [boundary_conditions.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/boundary_conditions.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/hydro/entity.py`

Condições de contorno por usina: o volume inicial de cada usina convertida (`UH` operada ou marcada `NW`), em hm³, inclusive o volume morto inicial da usina que o enche; para a usina que declara `VI`, as janelas `past_defluences` da água em trânsito; para cada térmica GNL, as janelas `commitments` e, com calendário pós-estudo, os limites `post_study_bounds` sobre os estágios pós-estudo de `stages.json`. Cada usina aparece uma vez, em ordem crescente de id, só com os campos que o deck traz. Quando `vazoes` traz observações anteriores ao estudo, cada usina recebe as janelas `recent_inflows`, lidas no seu posto de acoplamento; sem observações, nenhuma usina as recebe.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `hydros[].hydro_id` | `dadger.rvN` › `UH` › `codigo_usina`, `dadger.rvN` › `VI` › `codigo_usina` *(derivado)* | O próprio `codigo_usina` das usinas convertidas (linhas `UH` com `volume_inicial` ou marcadas `NW`). Com cortes de fronteira a importar, seguem-se as usinas auxiliares de acoplamento (ver `hydros[].id` de `system/hydros.json`), com id `1000 + codigo_usina`. Uma entrada por usina, ordenada pelo id; a usina que libera a defluência em trânsito (a de montante do arco `VI`) leva também as janelas `past_defluences`. |
| `hydros[].storage_hm3` | `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `UH` › `volume_morto_inicial`, `dadger.rvN` › `UH` › `estagio_inicio_producao`, `dadger.rvN` › `UH` › `configuracao_newave`, `hidr.dat` › `volume_minimo, volume_maximo`, `hidr.dat` › `tipo_regulacao, volume_referencia`, `dadger.rvN` › `AC` › `VOLMIN, VOLMAX` | `volume_inicial` (% do volume útil) resolvido sobre a faixa efetiva do estágio inicial: `vmin + pct/100 · (vmax − vmin)`, com `vmin`/`vmax` do cadastro após os `AC VOLMIN`/`VOLMAX` vigentes no estágio 0, limitado à faixa. Usinas a fio d'água (`tipo_regulacao` = `D`) colapsam ao `volume_referencia` independentemente do percentual. Uma usina marcada `NW` começa vazia, como no DECOMP: 0 hm³, qualquer que seja o `volume_inicial` ou o `volume_morto_inicial` do seu `UH`, que a conversão ignora e lista no aviso informativo `decomp-dormant-plant-volume-ignored`; o volume mínimo dela em `system/hydros.json` desce a 0 (ver `hydros[].reservoir.min_storage_hm3`). Num `UH` não marcado `NW`, o `volume_morto_inicial` (campo 8) substitui o `volume_inicial`, que o DECOMP então ignora, e a usina segue uma de três rotas. Volume morto no volume mínimo da usina ou acima dele: a usina começa nesse volume, limitado à faixa do estágio 0, sem enchimento (aviso informativo `decomp-filling-dead-volume-full`). Volume morto abaixo do mínimo e ao menos uma taxa `VM` não nula antes do estágio `estagio_inicio_producao`: a usina enche o volume morto, e o volume lido, sem limitar à faixa, é o armazenamento de enchimento da condição de contorno, que este arquivo grava neste mesmo campo (aviso informativo `decomp-filling-plant`). Volume morto abaixo do mínimo sem taxa `VM` não nula antes desse estágio: o enchimento não é convertido, e a usina começa no mínimo da faixa do estágio 0, como se o volume morto estivesse cheio, com mais água que no DECOMP até entrar em operação (aviso `decomp-dead-volume-filling-unconverted`). Uma usina auxiliar de acoplamento, sem armazenamento, entra com 0. |
| `hydros[].past_defluences[].start_date` | `dadger.rvN` › `VI` › `duracao`, `dadger.rvN` › `DP` › `duracao`, `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado; condicional: somente quando a usina declara `VI`, está operada e tem arco de jusante)* | Início de cada janela, caminhando para trás a partir do início do estudo em passos de uma semana operativa (duração do estágio 0), com a última janela truncada no intervalo em trânsito `[início − duracao, início)`, para cobri-lo sem lacuna. Uma janela por período de defluência pré-estudo. |
| `hydros[].past_defluences[].end_date` | `dadger.rvN` › `VI` › `duracao`, `dadger.rvN` › `DP` › `duracao`, `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado; condicional: somente quando a usina declara `VI`, está operada e tem arco de jusante)* | Fim de cada janela; a mais recente termina no início do estudo (nada datado no futuro) e cada janela encosta na seguinte, sem lacuna. |
| `hydros[].past_defluences[].value_m3s` | `dadger.rvN` › `VI` › `vazao_1..vazao_5` *(condicional: somente quando a usina declara `VI`, está operada e tem arco de jusante)* | Defluência da semana correspondente (`VI.vazao_k`, da mais recente para a mais antiga), em m³/s. Se o intervalo em trânsito precisa de mais janelas que as vazões declaradas, a mais antiga é reutilizada para manter a cobertura. |
| `hydros[].recent_inflows[].start_date` | `vazoes.rvN` › `observacoes_mensais · mes`, `vazoes.rvN` › `observacoes_semanais · semana`, `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado; condicional: somente quando `vazoes` traz observações mensais ou semanais anteriores ao estudo)* | Início de cada janela de observação anterior ao estudo, do mais antigo ao mais recente: os meses civis de `observacoes_mensais` (`mes` = N é o mês anterior ao primeiro mês operativo) e as semanas de 7 dias de `observacoes_semanais` que terminam no início do estudo. As janelas param no início do mês operativo, sem sobreposição; a primeira semana que começa no mês anterior é recortada nele. |
| `hydros[].recent_inflows[].end_date` | `vazoes.rvN` › `observacoes_mensais · mes`, `vazoes.rvN` › `observacoes_semanais · semana`, `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado; condicional: somente quando `vazoes` traz observações mensais ou semanais anteriores ao estudo)* | Fim exclusivo da janela: sete dias após o início numa semana; o primeiro dia do mês seguinte num mês, exceto o mais recente, que termina no início do mês operativo (ou do estudo, se anterior). |
| `hydros[].recent_inflows[].value_m3s` | `vazoes.rvN` › `observacoes_mensais · coluna do posto`, `vazoes.rvN` › `observacoes_semanais · coluna do posto`, `dadger.rvN` › `AC` › `NPOSNW`, `dadger.rvN` › `AC` › `NUMPOS`, `hidr.dat` › `posto` *(condicional: somente quando `vazoes` traz observações mensais ou semanais anteriores ao estudo)* | Vazão observada no posto de acoplamento da usina (`AC NPOSNW`, senão `AC NUMPOS`, senão o `posto` de `hidr.dat`, cada um no último estágio), em m³/s, de cada janela, sem truncar valores negativos. Sem `AC NPOSNW`, esse posto é o de operação do último estágio, não o de todos os estágios: um `AC NUMPOS` com data pode fazer o posto do estágio inicial, que a operação lê, diferir dele. Cada usina convertida recebe as janelas do seu posto; uma usina auxiliar de acoplamento recebe 0 nas mesmas janelas. |
| `thermals` | `dadgnl.rvN` › `TG` › `codigo_usina` | Lista vazia quando `dadgnl` não declara usinas GNL (registros `TG`); caso contrário, ver os campos `thermals[].*`. |
| `thermals[].thermal_id` | `dadgnl.rvN` › `TG` › `codigo_usina` *(derivado; condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado)* | Id da térmica GNL criada em `system/thermals.json` (o id é o `codigo_usina` de `TG`). Uma entrada por térmica, ordenada pelo id. |
| `thermals[].commitments[].start_date` | `dadgnl.rvN` › `GL` › `estagio, data_inicio`, `dadgnl.rvN` › `GS` › `mes, semanas`, `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado; condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado)* | Janelas de classe 2 (dentro do estudo): a data de início de cada estágio do estudo coberto pelo lead `lead_time_hours` (até o corte já comandado), ou seja, todos os estágios do estudo. Janelas de classe 4 (já comandadas): uma por semana `GL` que o `GS` atribui a um mês após o estudo, pela posição (`estagio`) e não pela data; começa na `data_inicio` da semana, ou no fim do horizonte quando a semana começa antes dele (a primeira semana do mês 3 a partir da RV1), e há um stub a 0 MW do fim do horizonte até a primeira delas. Sem semana `GL` após o estudo (RV0), o mês seguinte começa na semana seguinte à última semana `GL`: se ela começa depois do fim do horizonte, os dias até ela são um stub a 0 MW (01 e 02/10 quando a última semana `GL` termina em 30/09); se começa antes, não há stub. Num estudo só de estágios mensais: a data de início de cada um dos `lag` (`NL`) primeiros estágios do estudo, decididos antes dele; um `GL` após o fim do horizonte é rejeitado. |
| `thermals[].commitments[].end_date` | `dadgnl.rvN` › `GL` › `data_inicio`, `dadger.rvN` › `DP` › `duracao` *(derivado; condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado)* | Classe 2: a data final do estágio do estudo. Classe 4: a `data_inicio` da semana `GL` seguinte, ou uma semana operativa (168 h) após o início na última janela. Nenhuma janela pode cruzar o fim do horizonte. |
| `thermals[].commitments[].value_mw` | `dadgnl.rvN` › `GL` › `geracao`, `dadgnl.rvN` › `GL` › `duracao`, `dadgnl.rvN` › `TG` › `inflexibilidade, disponibilidade`, `cortesh.dat` › `duracoes_patamares` *(condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado)* | MW comprometido: média de `geracao` ponderada pelas `duracao` de patamar de cada registro `GL`; uma semana após o horizonte, que vem sem `duracao`, usa as frações de patamar do mês em que o `GS` a coloca, lidas do `cortesh.dat` (com aviso, as horas de patamar do último estágio do estudo quando o arquivo falta ou não cobre o mês; com aviso também quando a `geracao` difere entre patamares). Nas janelas de classe 2, as semanas `GL` que o `GS` atribui ao estudo e que caem no estágio são refundidas por horas sobre o estágio (0 onde não há nenhuma); a semana que o `GS` coloca no mês seguinte não entra no último estágio, mesmo quando começa antes do fim do horizonte; como no DECOMP, a última semana do estudo cobre os dias até o fim do horizonte, com o seu MW por patamar e as horas de patamar que restam no estágio. O valor é limitado, com aviso, à faixa de `TG` do seu estágio (inflexibilidade e disponibilidade ponderadas pelas horas de patamar, herdando o último `TG` declarado); as janelas de classe 4 usam a do último estágio do estudo. |
| `thermals[].post_study_bounds[].stage_id` | `dadgnl.rvN` › `GL` › `data_inicio` *(derivado; condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado e um calendário `GS`, ou num estudo só de estágios mensais)* | Id do estágio pós-estudo em `post_study_thermal_stages` de `stages.json`; apenas os estágios cujo início é igual ou posterior ao corte já comandado da usina recebem uma linha. Num estudo só de estágios mensais, os `lag` (`NL`) primeiros meses pós-estudo, decididos dentro do estudo. Ordenado pelo id. |
| `thermals[].post_study_bounds[].cost_per_mwh` | `dadgnl.rvN` › `TG` › `cvu`, `dadgnl.rvN` › `GS` › `mes, semanas`, `dadger.rvN` › `DP` › `duracao` *(condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado e um calendário `GS`, ou num estudo só de estágios mensais)* | `cvu_1..3` do `TG` do mês a que o `GS` atribui o intervalo em que o estágio começa, como o DECOMP, mesmo quando o estágio termina no mês civil seguinte ou começa no mês seguinte ao atribuído; um estágio em cujo início não começa intervalo do `GS` usa o mês civil do início. O eixo de estágios do `TG` continua após o estudo, um estágio por mês, herdando o último declarado, e cada `TG` é ponderado pelas horas de patamar do último estágio do estudo. Num estudo só de estágios mensais, o próprio mês pós-estudo. Um `TG` além dos meses que os estágios pós-estudo cobrem interrompe a conversão, assim como um estágio que o `GS` atribui a um mês fora deles. |
| `thermals[].post_study_bounds[].min_mw` | `dadgnl.rvN` › `TG` › `inflexibilidade`, `dadger.rvN` › `DP` › `duracao` *(condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado e um calendário `GS`, ou num estudo só de estágios mensais)* | `inflexibilidade_1..3` do mesmo `TG`, com a mesma ponderação. |
| `thermals[].post_study_bounds[].max_mw` | `dadgnl.rvN` › `TG` › `disponibilidade`, `dadger.rvN` › `DP` › `duracao` *(condicional: somente quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado e um calendário `GS`, ou num estudo só de estágios mensais)* | `disponibilidade_1..3` do mesmo `TG`, com a mesma ponderação. |

### `system/buses.json`

**Lê:** `dadger.rvN` (`SB`, `CD`, `UH`, `CT`, `DP`, `DT`)  
**Quando:** sempre.  
**Esquema:** [buses.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/buses.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/network.py`

Uma barra por submercado de `SB` (inclusive o fictício), mais uma barra de transbordo `IV` criada pela conversão; a curva de déficit vem de `CD`.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `buses[].id` | `dadger.rvN` › `SB` › `codigo_submercado` *(derivado)* | O próprio `codigo_submercado` de `SB`; a barra de transbordo `IV`, a que o deck não dá código, recebe o id 6, o código de submercado que os arquivos LIBS dão a ela. Um deck que declare o subsistema 6 em `SB`, ou o mesmo código em dois registros `SB`, interrompe a conversão. |
| `buses[].name` | `dadger.rvN` › `SB` › `nome_submercado` | Nome do submercado sem espaços laterais; `IV` para a barra de transbordo (o nome é reservado e não pode aparecer em `SB`). |
| `buses[].operational_start_date` | `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado)* | Data de início do estudo; submercados não têm data de entrada, o valor serve apenas à ordenação canônica. |
| `buses[].deficit_segments[].cost` | `dadger.rvN` › `CD` › `codigo_curva`, `dadger.rvN` › `CD` › `custo`, `dadger.rvN` › `CD` › `estagio` | Um segmento por curva `CD` do submercado, em ordem crescente de `codigo_curva`, cada um com o custo único da sua curva, em R$/MWh, direto. Uma curva cujo custo varia entre patamares de carga ou estágios interrompe a conversão, assim como um custo não positivo ou que não cresce de uma curva para a seguinte. Um submercado com `CD` mantém seus segmentos mesmo com toda a carga `DP` (demanda do submercado) zerada. Submercados sem `CD` (os fictícios, com toda a carga `DP` zerada, e a barra `IV`) omitem o bloco e herdam a curva global de `penalties.json`. Um submercado com carga `DP` e sem `CD`, e um deck sem nenhum `CD`, interrompem a conversão. Um registro `CD` em estágio fora do calendário, ou uma curva declarada pela primeira vez depois do estágio 1, também interrompe a conversão. |
| `buses[].deficit_segments[].depth_mw` | `dadger.rvN` › `CD` › `limite_superior`, `dadger.rvN` › `DP` › `carga`, `dadger.rvN` › `DP` › `duracao` | Profundidade-base do segmento: o `limite_superior` da curva `CD`, em % da carga, vezes a carga `DP` do submercado, em MW, sem a carga da ANDE (a estatal paraguaia de eletricidade) que o `RI` declara para Itaipu. É a média ponderada pelas horas de patamar sobre todos os estágios e patamares de carga do calendário de uma vez, não uma média das médias por estágio. Nulo no último segmento e em um submercado de uma só curva. Os `limite_superior` das curvas de cada estágio e patamar de carga devem somar ao menos 100 % da carga, contando o da última curva; uma soma menor interrompe a conversão. Um `limite_superior` ou custo em branco em qualquer curva, ou um `limite_superior` negativo ou não finito antes da última curva, também interrompe a conversão. |

### `system/lines.json`

**Lê:** `dadger.rvN` (`IA`, `RI`, `SB`, `UH`, `CT`, `DP`, `DT`, `CD`), `hidr.dat`  
**Quando:** sempre.  
**Esquema:** [lines.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/lines.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/network.py`

Uma linha por par de submercados de `IA`. Quando Itaipu (código 66) é operada e `IA` não liga `IV` ao submercado dela, a conversão acrescenta a linha `IV-SE` com a capacidade de 60 Hz de `RI`. Sem nenhuma linha (sem `IA` e sem a linha `IV-SE` de Itaipu), o arquivo não é escrito. Linhas que tocam uma barra fictícia recebem metade do custo de intercâmbio global.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `lines[].id` | `dadger.rvN` › `IA` › `nome_submercado_de, nome_submercado_para` *(derivado)* | Pares ordenados por (id da barra de origem, id da barra de destino); a linha `IV-SE` criada pela conversão recebe o id seguinte ao último par de `IA`. |
| `lines[].name` | `dadger.rvN` › `IA` › `nome_submercado_de, nome_submercado_para` *(derivado)* | `{de}-{para}` com os nomes de `IA`; `IV-SE` para a linha criada pela conversão. |
| `lines[].operational_start_date` | `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado)* | Data de início do estudo. |
| `lines[].exchange_cost` | `dadger.rvN` › `SB` › `codigo_submercado`, `dadger.rvN` › `CD` › `codigo_submercado` *(derivado)* | Presente só nas linhas cuja barra de origem ou de destino é fictícia: um submercado de `SB` sem registro `CD`, ou a barra de transbordo `IV` criada pela conversão (inclusive a linha `IV-SE` criada pela conversão). Vale 0.0001 × 0.5 = 0.00005 R$/MWh, metade do intercâmbio global, para que uma rota real→fictício→real custe o mesmo que o intercâmbio direto. As demais linhas usam o valor global de `penalties.json`. |
| `lines[].source_bus_id` | `dadger.rvN` › `IA` › `nome_submercado_de` | Barra resolvida pelo nome de origem (`IV` resolve para a barra de transbordo). Na linha `IV-SE` criada, a barra de transbordo. |
| `lines[].target_bus_id` | `dadger.rvN` › `IA` › `nome_submercado_para`, `hidr.dat` › `submercado (usina 66)` | Barra resolvida pelo nome de destino. Na linha `IV-SE` criada, a barra do `submercado` de Itaipu no cadastro. |
| `lines[].capacity.direct_mw` | `dadger.rvN` › `IA` › `limite_de_para`, `dadger.rvN` › `RI` › `geracao_maxima_60_hz` | Maior limite de→para entre os patamares do estágio 1 (`limite_de_para_k`); o sentinela 99999 passa como capacidade grande. Na linha `IV-SE` criada, o maior `geracao_maxima_60_hz` de `RI` em todos os estágios e patamares (99999 sem `RI`). |
| `lines[].capacity.reverse_mw` | `dadger.rvN` › `IA` › `limite_para_de`, `dadger.rvN` › `RI` › `geracao_maxima_60_hz` | Maior limite para→de entre os patamares do estágio 1 (`limite_para_de_k`). Na linha `IV-SE` criada, o mesmo valor do sentido direto. |

### `system/thermals.json`

**Lê:** `dadger.rvN` (`CT`, `SB`, `UH`, `DP`, `DT`), `dadgnl.rvN` (opcional) (`TG`, `GL`, `GS`, `NL`), `cortesh.dat` (opcional)  
**Quando:** sempre.  
**Esquema:** [thermals.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/thermals.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/thermal.py`

Uma térmica por `codigo_usina` de `CT`, com os valores do estágio 1 ponderados pelas horas de patamar; as térmicas GNL de `dadgnl` (ausentes de `CT`) entram com o seu código de `TG` como id, em ordem de id junto com as de `CT`, marcadas como despacho antecipado.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `thermals[].id` | `dadger.rvN` › `CT` › `codigo_usina`, `dadgnl.rvN` › `TG` › `codigo_usina` *(derivado)* | O próprio `codigo_usina`, de `CT` ou, para uma térmica GNL, de `TG`; um código declarado nos dois registros é recusado. |
| `thermals[].name` | `dadger.rvN` › `CT` › `nome_usina`, `dadgnl.rvN` › `TG` › `nome` | Nome da usina sem espaços laterais. |
| `thermals[].operational_start_date` | `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado)* | Data de entrada em operação registrada no bridge para o código e o nome da usina (SIGA e demais fontes públicas; início previsto no PMO para as futuras), também para as GNL. Usina sem registro, ou cujo código está registrado com outro nome: data de início do estudo, com nota. É chave de ordenação, não porta de entrada em operação. |
| `thermals[].bus_id` | `dadger.rvN` › `CT` › `codigo_submercado`, `dadgnl.rvN` › `TG` › `codigo_submercado` | Barra do submercado declarado. |
| `thermals[].cost_per_mwh` | `dadger.rvN` › `CT` › `cvu`, `dadger.rvN` › `DP` › `duracao`, `dadgnl.rvN` › `TG` › `cvu` | CVU do estágio 1 por patamar (`cvu_k`, em branco lido como 0), ponderado pelas horas de patamar de `DP`. GNL: o mesmo com o `TG` do estágio 1. Nas térmicas de `CT`, todo estágio, o 1 inclusive, tem linha em `constraints/thermal_bounds.parquet`, por patamar quando os `cvu_k` diferem. |
| `thermals[].generation.min_mw` | `dadger.rvN` › `CT` › `inflexibilidade`, `dadger.rvN` › `DP` › `duracao`, `dadgnl.rvN` › `TG` › `inflexibilidade` | Inflexibilidade do estágio 1 por patamar, ponderada pelas horas de patamar. GNL: a menor inflexibilidade de `TG` entre os estágios, cada um ponderado pelas suas horas de patamar (um estágio sem registro `TG` herda o último declarado, como em `CT`), para que todo compromisso dentro da capacidade do seu estágio seja aceito. |
| `thermals[].generation.max_mw` | `dadger.rvN` › `CT` › `disponibilidade`, `dadger.rvN` › `DP` › `duracao`, `dadgnl.rvN` › `TG` › `disponibilidade` | Disponibilidade do estágio 1 por patamar, ponderada pelas horas de patamar. GNL: a maior disponibilidade de `TG` entre os estágios, com a mesma ponderação e herança da inflexibilidade. |
| `thermals[].anticipated_config.lead_time_hours` | `dadgnl.rvN` › `GL` › `data_inicio`, `dadgnl.rvN` › `GS` › `mes, semanas`, `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado; condicional: somente nas térmicas GNL de um estudo com semanas operativas, quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado)* | Lead físico por usina, em horas: da data de início do estudo até o fim da última semana já comandada da usina em `GL` (o corte de classe 4), ou, sem nenhuma, até o início da semana seguinte à última semana `GL` quando ela começa depois do fim do horizonte, senão até o fim do horizonte. Sem calendário `GS`, a duração do primeiro estágio. |
| `thermals[].anticipated_config.lead_stages` | `dadgnl.rvN` › `NL` › `lag` *(derivado; condicional: somente nas térmicas GNL de um estudo só de estágios mensais, quando `dadgnl` declara usinas GNL (registros `TG`), mesmo com todo `GL` zerado)* | O `lag` da usina em `NL`, em estágios: o despacho entregue no estágio m é decidido no estágio m − lag. Cada mês `GS` precisa ter um único intervalo, e o `lag` fica entre 1 e o número de estágios do estudo. |
| `thermals[].entry_stage_id` | — *(sempre nulo; condicional: somente nas térmicas GNL, quando `dadgnl` declara usinas GNL (registros `TG`))* | Sempre nulo: térmicas GNL estão ativas em todo o horizonte. Térmicas de `CT` omitem o campo. |
| `thermals[].exit_stage_id` | — *(sempre nulo; condicional: somente nas térmicas GNL, quando `dadgnl` declara usinas GNL (registros `TG`))* | Sempre nulo: térmicas GNL não saem dentro do horizonte. Térmicas de `CT` omitem o campo. |

### `system/hydros.json`

**Lê:** `dadger.rvN` (`UH`, `SB`, `CT`, `DP`, `DT`, `AC`, `MP`, `FD`, `HQ`, `LQ`, `CQ`, `VI`, `VM`, `DF`, `EV`, `VL`, `VU`, `VA`), `hidr.dat`, `polinjus.csv` (opcional), `vazoes.rvN`  
**Quando:** sempre.  
**Esquema:** [hydros.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/hydros.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/hydro/entity.py`

Uma entrada por usina hidráulica convertida (registro `UH` com `volume_inicial` preenchido ou marcado `NW`), ordenada pelo id Novomodelo; o cadastro vem do `hidr.dat` com as modificações `AC` já resolvidas por estágio, e o bloco `diversion` é acoplado só depois da resolução dos limites. Com cortes de fronteira a importar, o caso ganha ainda as usinas auxiliares de acoplamento (ver `hydros[].id`).

| Campo | Origem | Transformação |
| --- | --- | --- |
| `hydros[].id` | `dadger.rvN` › `UH` › `codigo_usina`, `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `UH` › `configuracao_newave` *(derivado)* | O próprio `codigo_usina` dos registros `UH` convertidos: os operados (com `volume_inicial`) e os marcados `NW`, que o DECOMP não opera mas cujos cortes de fronteira precificam. Registros `UH` sem volume inicial e sem a marca `NW` são só de acoplamento e ficam fora do conjunto convertido, com aviso. Com cortes de fronteira a importar, cada usina cuja vazão de acoplamento difere da de operação no último estágio, e cada linha do corte que nenhuma usina convertida leva, ganha uma usina auxiliar de acoplamento com id 1000 + `codigo_usina` e nome `ACOPL-<código> <nome>`. Uma usina convertida de código 1000 ou maior interrompe a conversão: os ids a partir de 1000 são os das usinas auxiliares. |
| `hydros[].name` | `hidr.dat` › `nome_usina` | Nome cadastral da usina no `hidr.dat`, sem espaços nas pontas. |
| `hydros[].operational_start_date` | `dadger.rvN` › `DT` › `dia`, `dadger.rvN` › `DT` › `mes`, `dadger.rvN` › `DT` › `ano`, `dadger.rvN` › `DP` › `duracao`, `dadger.rvN` › `UH` › `configuracao_newave`, `dadger.rvN` › `UH` › `volume_morto_inicial`, `dadger.rvN` › `UH` › `estagio_inicio_producao` *(derivado)* | Data de entrada em operação registrada no bridge para o código e o nome da usina (SIGA e demais fontes públicas; início previsto no PMO para as futuras). Usina sem registro, ou cujo código está registrado com outro nome, leva, com nota, a data derivada do deck: início do estudo (`DT`) para a que produz desde o primeiro estágio. Uma usina com `volume_morto_inicial` que só produz depois dele (`estagio_inicio_producao` maior que 1) leva a data de início desse estágio (`DT` mais as durações de `DP` dos estágios anteriores), o mesmo estágio de `hydros[].entry_stage_id`. Uma usina marcada `NW`, ou que entra depois do último estágio, leva a data de fim do último estágio, isto é, o fim do horizonte. |
| `hydros[].entry_stage_id` | `dadger.rvN` › `UH` › `configuracao_newave`, `dadger.rvN` › `UH` › `volume_morto_inicial`, `dadger.rvN` › `UH` › `estagio_inicio_producao`, `dadger.rvN` › `DP` › `duracao` *(derivado)* | Nulo (ausente) para as usinas operadas que produzem desde o primeiro estágio. Usina com `volume_morto_inicial` que só produz depois dele: `estagio_inicio_producao` (campo 7, contado de 1) menos 1, e o número de estágios do estudo quando o campo está além do último estágio. A usina que enche o volume morto fica em enchimento até esse estágio; a de volume morto já cheio, ou sem taxa `VM` não nula, que o conversor não enche, só passa a produzir nele. Campo 7 em branco vale 1. Usina marcada `NW`: o número de estágios do estudo, o primeiro estágio além do horizonte, de modo que ela fica em enchimento em todos os estágios, com turbinamento, vertimento e desvio nulos e a afluência repassada à primeira usina em operação a jusante. |
| `hydros[].filling.start_stage_id` | — *(constante; condicional: somente para a usina que enche o volume morto: `volume_morto_inicial` abaixo do volume mínimo e ao menos uma taxa `VM` não nula antes de `estagio_inicio_producao`)* | Sempre 0: o enchimento começa no primeiro estágio do caso, em que a usina já está abaixo do volume mínimo. |
| `hydros[].filling.filling_min_rate_m3s` | — *(constante; condicional: somente para a usina que enche o volume morto: `volume_morto_inicial` abaixo do volume mínimo e ao menos uma taxa `VM` não nula antes de `estagio_inicio_producao`)* | Sempre 0.0 m³/s: o bloco de enchimento não leva piso de taxa próprio. |
| `hydros[].downstream_id` | `hidr.dat` › `codigo_usina_jusante`, `dadger.rvN` › `AC` › `NUMJUS`, `dadger.rvN` › `UH` › `codigo_usina` | Id Novomodelo da primeira usina convertida (operada ou marcada `NW`) encontrada descendo a cascata pela jusante efetiva (`codigo_usina_jusante`, sobrescrito por `AC NUMJUS`) do estágio inicial; usinas não convertidas no caminho são atravessadas e o código 0 (foz) resulta em nulo. Um `AC NUMJUS` que varia ao longo do horizonte gera aviso e só o vínculo do estágio inicial é usado. |
| `hydros[].reservoir.min_storage_hm3` | `hidr.dat` › `volume_minimo`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `AC` › `COTVOL`, `hidr.dat` › `a0_volume_cota..a4_volume_cota` | Menor valor, ao longo dos estágios, do `volume_minimo` efetivo (`AC VOLMIN` em vigor a partir do estágio resolvido pelo trio mês/semana/ano). Usina a fio d'água (`tipo_regulacao` = D) colapsa para `volume_referencia` (ou `volume_minimo` quando ausente ou não positivo). Usina cujo `AC` fixa o nível: a que tem, em algum estágio do horizonte, com ou sem data, um `AC COTVOL` em vigor cujo polinômio é uma constante (só o coeficiente 1 não nulo: a cota do nível) ou `AC VOLMIN` e `AC VOLMAX` em vigor com o mesmo volume (o volume do nível), e cuja faixa do `hidr.dat` tem `volume_minimo` menor que `volume_maximo` e contém o `volume_referencia`, positivo, qualquer que seja o `tipo_regulacao`; a usina cuja faixa falha essa condição segue as regras gerais. A faixa declarada dessa usina contém o volume de cada estágio (ver `fitting_window.volume_min_hm3` em `system/hydro_production_models.json`), que pode ficar fora da faixa do `hidr.dat` e em que a FPHA é ajustada (o Novomodelo limita a janela de ajuste à faixa declarada). Usina a fio d'água: o menor entre o `volume_minimo` do `hidr.dat`, sem `AC VOLMIN` e sem o colapso a fio d'água, e os volumes dos estágios; o armazenamento da usina operada fica travado no `volume_referencia` em todos os estágios por `constraints/hydro_bounds.parquet`. Usina reservatório (`M` ou `S`): o menor entre o valor das regras gerais e os volumes dos estágios; o armazenamento fica, em cada estágio, na faixa efetiva do estágio, que é o volume do nível onde `AC VOLMIN` é igual a `AC VOLMAX` (ver `min_storage_hm3` em `constraints/hydro_bounds.parquet`). Quando o volume de todo estágio é o volume do nível, a usina reservatório declara um ponto só se esse volume não muda no horizonte, com volume útil zero, como no DECOMP; se ele muda, a faixa vai do menor ao maior volume do nível, para conter todos os estágios, sem conferência contra o DECOMP. Usina marcada `NW`: esse menor valor desce a 0, o volume com que ela começa (ver `hydros[].storage_hm3` em `boundary_conditions.json`), porque o Novomodelo recusa um volume inicial abaixo do mínimo; o máximo, a data de entrada e o resto da entrada não mudam, e o aviso informativo `hydro-dormant-storage-held` lista a usina quando o mínimo do cadastro é maior que 0. |
| `hydros[].reservoir.max_storage_hm3` | `hidr.dat` › `volume_maximo`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `AC` › `COTVOL`, `hidr.dat` › `a0_volume_cota..a4_volume_cota` | Maior valor, ao longo dos estágios, do `volume_maximo` efetivo (`AC VOLMAX` em vigor a partir do estágio resolvido). Usina a fio d'água (`tipo_regulacao` = D) colapsa para `volume_referencia`, igual ao mínimo; estágios com faixa mais estreita que o envelope vão para `constraints/hydro_bounds.parquet`. Usina cujo `AC` fixa o nível (ver `min_storage_hm3`): o maior entre os volumes dos estágios e o `volume_maximo` do `hidr.dat`, sem `AC VOLMAX` e sem o colapso a fio d'água, na usina a fio d'água, ou o valor das regras gerais na usina reservatório. |
| `hydros[].outflow.min_outflow_m3s` | `dadger.rvN` › `UH` › `vazao_defluente_minima` | Vazão defluente mínima declarada no `UH` da usina; 0.0 quando o campo está em branco. O mínimo por REE do `RQ` não entra aqui: vai para `constraints/hydro_bounds.parquet`. |
| `hydros[].outflow.max_outflow_m3s` | — *(sempre nulo)* | Sempre nulo: o DECOMP não declara defluência máxima cadastral. Um teto de `QDEF` (RHQ de termo único) vai para `constraints/hydro_bounds.parquet`. |
| `hydros[].spillage.max_spillage_m3s` | `dadger.rvN` › `UH` › `limite_superior_vertimento` *(condicional: somente quando o `UH` da usina declara um teto de vertimento finito (campo 9))* | Teto estático de vertimento do `UH` (campo 9, em m³/s), aplicado pelo Novomodelo a todos os patamares; o default 1.0e+21 e o campo em branco não geram o objeto `spillage`. |
| `hydros[].spillage.min_spillage_m3s` | — *(sempre nulo; condicional: somente quando o `UH` da usina declara um teto de vertimento finito (campo 9))* | Sempre nulo: o DECOMP não declara piso de vertimento cadastral. |
| `hydros[].generation.model` | `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `dadger.rvN` › `AC` › `COTVOL`, `hidr.dat` › `produtibilidade_especifica`, `dadger.rvN` › `AC` › `PROESP` *(derivado)* | `fpha` quando o polinômio cota-volume efetivo (pós `AC COTVOL`) do estágio inicial não é identicamente nulo, a produtibilidade específica efetiva (pós `AC PROESP`) é positiva e o engolimento e a potência nominais efetivos (maior valor ao longo dos estágios, pós `AC NUMCON`/`NUMMAQ`/`POTEFE`/`VAZEFE`) são positivos; caso contrário `constant_productivity`, e a usina excluída só pela capacidade nula é listada em diagnóstico informativo, com o ρ_eq em `system/hydro_energy_productivity.parquet`. |
| `hydros[].generation.min_turbined_m3s` | — *(constante)* | Sempre 0.0: o cadastro não traz engolimento mínimo; pisos de `QTUR` (RHQ) vão para `constraints/hydro_bounds.parquet`. |
| `hydros[].generation.max_turbined_m3s` | `hidr.dat` › `numero_conjuntos_maquinas`, `hidr.dat` › `maquinas_conjunto_1..5`, `hidr.dat` › `vazao_nominal_conjunto_1..5`, `hidr.dat` › `potencia_nominal_conjunto_1..5`, `hidr.dat` › `queda_nominal_conjunto_1..5`, `hidr.dat` › `tipo_turbina`, `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas`, `hidr.dat` › `tipo_perda`, `dadger.rvN` › `AC` › `NUMCON`, `dadger.rvN` › `AC` › `NUMMAQ`, `dadger.rvN` › `AC` › `VAZEFE`, `dadger.rvN` › `AC` › `POTEFE`, `dadger.rvN` › `AC` › `ALTEFE`, `dadger.rvN` › `AC` › `COTVOL`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `dadger.rvN` › `AC` › `PROESP`, `dadger.rvN` › `AC` › `JUSMED`, `dadger.rvN` › `AC` › `PERHID`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `codigo_usina_jusante`, `hidr.dat` › `numero_polinomios_jusante`, `hidr.dat` › `referencia_jusante_k`, `hidr.dat` › `a0_jusante_k..a4_jusante_k`, `hidr.dat` › `posto`, `polinjus.csv` › `hidreletrica_curvajusante · nivel_montante_referencia`, `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · limite_superior_vazao_jusante`, `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0..coeficiente_a4`, `vazoes.rvN` › `previsoes · coluna do posto`, `vazoes.rvN` › `cenarios_gerados · coluna do posto`, `vazoes.rvN` › `probabilidades · probabilidade (estagio terminal)`, `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `DP` › `duracao_patamar`, `dadger.rvN` › `AC` › `NUMJUS`, `dadger.rvN` › `AC` › `NUMPOS`, `dadger.rvN` › `MP` › `manutencao`, `dadger.rvN` › `FD` › `fator` | Maior valor, ao longo dos estágios, do engolimento máximo que o modelo de origem calcula antes da otimização: `min(qmaxT × MP × FD, Pdisp / ρ_eq)`. qmaxT é o ponto fixo `q = Σ máquinas × vazão nominal × ((h_mon − h_jus(q) − perdas) / h_ef)^k`, que parte do engolimento nominal e para quando dois passos diferem menos de 1 m³/s. h_mon é a cota do volume inicial (`UH`), limitado à faixa do estágio; h_jus vem das famílias do `polinjus` ou, sem o arquivo, dos polinômios de jusante do `hidr`, interpoladas pela cota da usina operada de jusante no seu volume mínimo (sem usina de jusante, a família de menor referência); h_ef é a média das quedas efetivas dos conjuntos (`queda_nominal_conjunto_k`, com `AC ALTEFE` por estágio) ponderada pelas máquinas (sem queda efetiva positiva em algum conjunto, qmaxT é o engolimento nominal); k = 0,5 (Francis/Pelton) ou 0,2 (Kaplan, `tipo_turbina` = 2). Quando a vazão que a usina não consegue reter no estágio (a incremental mais a das usinas a fio d'água a montante, menos o espaço livre do reservatório no estágio, nulo a fio d'água) passa do ponto fixo, qmaxT é o engolimento com essa vazão na curva de jusante. As vazões são as do modelo de origem, negativas incluídas; no estágio terminal, a média das aberturas ponderada pelas probabilidades. Pdisp é a potência instalada efetiva × `MP` × `FD`; ρ_eq é o da faixa inteira (reservatório) ou o do volume de referência (fio d'água). Para Itaipu (código 66) é a soma dos envelopes dos dois grupos. As vazões laterais (`VL`/`VU`) não entram na curva de jusante. |
| `hydros[].generation.min_generation_mw` | — *(constante)* | Sempre 0.0: o cadastro não traz geração mínima; pisos de `RE`/`FU` de termo único vão para `constraints/hydro_bounds.parquet`, e os pisos `RI` de Itaipu e os de `RE`/`FU` com `frequencia` para `constraints/hydro_unit_group_bounds.parquet`. |
| `hydros[].generation.max_generation_mw` | `hidr.dat` › `numero_conjuntos_maquinas`, `hidr.dat` › `maquinas_conjunto_1..5`, `hidr.dat` › `potencia_nominal_conjunto_1..5`, `dadger.rvN` › `AC` › `NUMCON`, `dadger.rvN` › `AC` › `NUMMAQ`, `dadger.rvN` › `AC` › `POTEFE` | Potência instalada nominal: soma, sobre os conjuntos efetivos, de máquinas × potência unitária (com `AC NUMCON`/`NUMMAQ`/`POTEFE` por estágio), tomando o máximo ao longo do horizonte; sem desconto de TEIF/IP nem de manutenção (`MP`/`FD` vão para `constraints/hydro_unit_group_bounds.parquet`). Para Itaipu (código 66) é a soma dos envelopes dos dois grupos por frequência. |
| `hydros[].unit_groups[].id` | `dadger.rvN` › `MP` › `frequencia`, `dadger.rvN` › `FD` › `frequencia`, `hidr.dat` › `numero_conjuntos_maquinas`, `dadger.rvN` › `AC` › `NUMCON` *(derivado)* | Um único grupo espelho com id 0 por usina. Itaipu (código 66) declara um grupo por frequência dos registros `MP`/`FD`, ids 0 e 1 em ordem crescente de frequência (0 = 50 Hz, conjunto 1 do cadastro; 1 = 60 Hz, conjunto 2). Um registro `MP` ou `FD` sem linha de Itaipu ou que mistura linhas com e sem `frequencia`, `MP` e `FD` com frequências diferentes ou sem nenhuma, um número de frequências diferente de dois e um número de conjuntos (pós `AC NUMCON`, no primeiro estágio) diferente de dois interrompem a conversão com `source-field-parse`. |
| `hydros[].unit_groups[].name` | `hidr.dat` › `nome_usina` | Nome da usina, copiado para cada grupo. |
| `hydros[].unit_groups[].bus_id` | `hidr.dat` › `submercado`, `dadger.rvN` › `SB` › `codigo_submercado` *(derivado)* | Id da barra do submercado da usina: o `submercado` do `hidr.dat`, que é o `codigo_submercado` de um `SB`. O grupo de 60 Hz de Itaipu (id 1) é colocado na barra de transbordo `IV` criada pelo conversor (corredor para Ivaiporã), de id 6; o de 50 Hz fica na barra do submercado da usina. |
| `hydros[].unit_groups[].min_generation_mw` | — *(constante)* | Sempre 0.0, espelhando o envelope da usina. |
| `hydros[].unit_groups[].max_generation_mw` | `hidr.dat` › `numero_conjuntos_maquinas`, `hidr.dat` › `maquinas_conjunto_1..5`, `hidr.dat` › `potencia_nominal_conjunto_1..5`, `dadger.rvN` › `AC` › `NUMCON`, `dadger.rvN` › `AC` › `NUMMAQ`, `dadger.rvN` › `AC` › `POTEFE` | Espelha `generation.max_generation_mw` da usina no grupo único. Para Itaipu, cada grupo recebe o envelope nominal (máximo ao longo dos estágios) do seu próprio conjunto; a soma dos dois é o envelope da usina por construção. |
| `hydros[].unit_groups[].min_turbined_m3s` | — *(constante)* | Sempre 0.0, espelhando o envelope da usina. |
| `hydros[].unit_groups[].max_turbined_m3s` | `hidr.dat` › `numero_conjuntos_maquinas`, `hidr.dat` › `maquinas_conjunto_1..5`, `hidr.dat` › `vazao_nominal_conjunto_1..5`, `hidr.dat` › `potencia_nominal_conjunto_1..5`, `hidr.dat` › `queda_nominal_conjunto_1..5`, `hidr.dat` › `tipo_turbina`, `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas`, `hidr.dat` › `tipo_perda`, `dadger.rvN` › `AC` › `NUMCON`, `dadger.rvN` › `AC` › `NUMMAQ`, `dadger.rvN` › `AC` › `VAZEFE`, `dadger.rvN` › `AC` › `POTEFE`, `dadger.rvN` › `AC` › `ALTEFE`, `dadger.rvN` › `AC` › `COTVOL`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `dadger.rvN` › `AC` › `PROESP`, `dadger.rvN` › `AC` › `JUSMED`, `dadger.rvN` › `AC` › `PERHID`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `codigo_usina_jusante`, `hidr.dat` › `numero_polinomios_jusante`, `hidr.dat` › `referencia_jusante_k`, `hidr.dat` › `a0_jusante_k..a4_jusante_k`, `hidr.dat` › `posto`, `polinjus.csv` › `hidreletrica_curvajusante · nivel_montante_referencia`, `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · limite_superior_vazao_jusante`, `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0..coeficiente_a4`, `vazoes.rvN` › `previsoes · coluna do posto`, `vazoes.rvN` › `cenarios_gerados · coluna do posto`, `vazoes.rvN` › `probabilidades · probabilidade (estagio terminal)`, `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `DP` › `duracao_patamar`, `dadger.rvN` › `AC` › `NUMJUS`, `dadger.rvN` › `AC` › `NUMPOS`, `dadger.rvN` › `MP` › `manutencao`, `dadger.rvN` › `FD` › `fator` | Espelha `generation.max_turbined_m3s` da usina no grupo único. Para Itaipu, cada grupo recebe o maior valor, ao longo dos estágios, de `min(T, Pdisp_g / ρ_eq)`, com T o limite da usina descrito em `max_turbined_m3s` de `constraints/hydro_bounds.parquet` e Pdisp_g a potência do conjunto × `MP` × `FD` da sua frequência. |
| `hydros[].specific_productivity_mw_per_m3s_per_m` | `hidr.dat` › `produtibilidade_especifica`, `dadger.rvN` › `AC` › `PROESP` *(condicional: somente para usinas com `generation.model` = `fpha`)* | Produtibilidade específica efetiva do estágio inicial (`AC PROESP` aplicado), em MW/(m³/s)/m, copiada sem conversão; o Novomodelo deriva ρ_eq dela na FPHA computada. |
| `hydros[].efficiency.type` | — *(constante; condicional: somente para usinas com `generation.model` = `fpha`)* | Sempre `constant`: o DECOMP não traz curva de rendimento por vazão ou queda. |
| `hydros[].efficiency.value` | `hidr.dat` › `produtibilidade_especifica`, `dadger.rvN` › `AC` › `PROESP` *(condicional: somente para usinas com `generation.model` = `fpha`)* | Rendimento adimensional da turbina η = ρ_esp / 0,00981 (a produtibilidade específica já embute g/1000 × η); um valor acima de 1,0 é truncado para 1,0 com aviso. |
| `hydros[].tailrace.type` | — *(constante; condicional: somente para usinas FPHA cujo `canal_fuga_medio` efetivo é positivo ou com registro `VL` de polinômio sem família no `polinjus`)* | Sempre `polynomial`: de grau zero no nível de jusante de reserva, ou o polinômio do `VL` (ver `hydros[].tailrace.coefficients[]`). |
| `hydros[].tailrace.coefficients[]` | `hidr.dat` › `canal_fuga_medio`, `dadger.rvN` › `AC` › `JUSMED`, `dadger.rvN` › `VL` › `coeficiente_a0 … coeficiente_a4` *(condicional: somente para usinas FPHA cujo `canal_fuga_medio` efetivo é positivo ou com registro `VL` de polinômio sem família no `polinjus`)* | Lista com um único coeficiente: o nível médio do canal de fuga efetivo (`AC JUSMED` aplicado) do estágio inicial, em metros. É o nível de jusante de reserva que o Novomodelo usa quando a usina não tem família em `system/tailrace_curves.parquet`. Quando a usina tem um `VL` com algum coeficiente a0 a a4 não nulo e nenhuma família no `polinjus`, a lista traz os cinco coeficientes do `VL` no lugar desse valor; com família no `polinjus`, o polinômio do `VL` é ignorado com aviso. |
| `hydros[].tailrace_flow.own_outflow_factor` | `dadger.rvN` › `VL` › `fator_impacto_defluencia`, `dadger.rvN` › `VU` › `fator_impacto_defluencia` *(derivado; condicional: somente para usinas FPHA com registro `VL`, `VU` ou `VA` e declaração diferente da padrão (fator 1.0 e listas vazias))* | Fator que multiplica a defluência da própria usina na cota de jusante: o `fator_impacto_defluencia` do primeiro `VL` da usina (1.0 sem `VL`), somado aos fatores dos `VU` cuja usina influenciadora é a própria usina. Usinas que mantêm o vertimento fora do canal de fuga (`VERTJU` 0) não têm declaração, e os registros delas são ignorados com aviso. |
| `hydros[].tailrace_flow.outflow_influences` | — *(constante; condicional: somente para usinas FPHA com declaração diferente da padrão e nenhum `VU` convertido (lista vazia))* | Lista vazia: nenhum `VU` da usina nomeia outra usina operada. |
| `hydros[].tailrace_flow.outflow_influences[].hydro_id` | `dadger.rvN` › `VU` › `codigo_usina_influenciadora` *(derivado; condicional: somente para usinas FPHA com ao menos um `VU` convertido que nomeia outra usina operada)* | Id Novomodelo da usina influenciadora, uma entrada por usina, em ordem crescente de id. Um `VU` cuja usina influenciadora não está no caso é ignorado. |
| `hydros[].tailrace_flow.outflow_influences[].factor` | `dadger.rvN` › `VU` › `fator_impacto_defluencia` *(derivado; condicional: somente para usinas FPHA com ao menos um `VU` convertido que nomeia outra usina operada)* | Fator da defluência da usina influenciadora na cota de jusante; `VU` repetidos da mesma usina influenciadora são somados. |
| `hydros[].tailrace_flow.incremental_inflow_influences` | — *(constante; condicional: somente para usinas FPHA com declaração diferente da padrão e nenhum `VA` convertido (lista vazia))* | Lista vazia: nenhum `VA` da usina nomeia um posto que uma usina operada tenha. |
| `hydros[].tailrace_flow.incremental_inflow_influences[].hydro_id` | `dadger.rvN` › `VA` › `codigo_posto_influenciador`, `hidr.dat` › `posto`, `dadger.rvN` › `AC` › `NUMPOS` *(derivado; condicional: somente para usinas FPHA com ao menos um `VA` convertido)* | Id Novomodelo da usina operada que tem o posto do `VA` (`posto` do `hidr`, com `AC NUMPOS` do estágio inicial), em ordem crescente de id; pode ser a própria usina. Um posto que nenhuma ou mais de uma usina operada tem faz o `VA` ser ignorado com aviso. |
| `hydros[].tailrace_flow.incremental_inflow_influences[].factor` | `dadger.rvN` › `VA` › `fator_impacto_incremental` *(derivado; condicional: somente para usinas FPHA com ao menos um `VA` convertido)* | Fator da vazão incremental da usina que tem o posto do `VA`; `VA` que mapeiam para a mesma usina são somados. |
| `hydros[].hydraulic_losses.type` | `hidr.dat` › `tipo_perda`, `hidr.dat` › `perdas`, `dadger.rvN` › `AC` › `PERHID` *(condicional: somente para usinas com `generation.model` = `fpha`)* | `factor` quando `tipo_perda` = 1 e a perda efetiva (`AC PERHID` aplicado) é positiva; `constant` quando `tipo_perda` = 2 e a perda é positiva; nos demais casos `factor` com valor 0.0, porque o Novomodelo exige o bloco em toda usina FPHA. |
| `hydros[].hydraulic_losses.value` | `hidr.dat` › `perdas`, `hidr.dat` › `tipo_perda`, `dadger.rvN` › `AC` › `PERHID` *(condicional: somente para usinas FPHA com `hydraulic_losses.type` = `factor`)* | Fração da queda bruta perdida: `perdas`/100 quando `tipo_perda` = 1; 0.0 quando a usina não tem perda modelada. |
| `hydros[].hydraulic_losses.value_m` | `hidr.dat` › `perdas`, `hidr.dat` › `tipo_perda`, `dadger.rvN` › `AC` › `PERHID` *(condicional: somente para usinas FPHA com `tipo_perda` = 2 e perda positiva)* | Perda de carga constante em metros, igual ao `perdas` efetivo (`AC PERHID` aplicado). |
| `hydros[].evaporation.coefficients_mm[]` | `dadger.rvN` › `UH` › `evaporacao`, `hidr.dat` › `evaporacao_JAN..evaporacao_DEZ`, `dadger.rvN` › `AC` › `COFEVA` *(condicional: somente quando o `UH` da usina liga o flag `evaporacao` e algum coeficiente mensal efetivo não é nulo)* | Os 12 coeficientes mensais de evaporação (mm/mês) do `hidr.dat`, de janeiro (índice 0) a dezembro, com o `AC COFEVA` aplicado; o Novomodelo os combina com a área de `system/hydro_geometry.parquet` e rateia cada estágio pela sua fração de horas do mês civil em que o estágio começa. O caso guarda um coeficiente por usina e mês: um `AC COFEVA` datado entra com o valor em vigor no primeiro estágio que lê aquele mês (no último estágio, se nenhum o lê), e uma mudança dentro do mês é avisada com `decomp-ac-cofeva-varies-within-month`. |
| `hydros[].evaporation.reference_volumes_hm3[]` | `dadger.rvN` › `EV` › `modelo`, `dadger.rvN` › `EV` › `volume_referencia`, `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `UH` › `volume_morto_inicial`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `dadger.rvN` › `AC` › `COTVOL`, `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `DT` › `dia, mes, ano`, `dadger.rvN` › `DP` › `duracao` *(condicional: somente quando a usina tem evaporação e o `dadger` traz o registro `EV` com o modelo linear (campo 2 = 1), ou a usina tem evaporação e o seu `AC` fixa o nível (ver `reservoir.min_storage_hm3`))* | Doze valores (hm³), um por mês civil. Numa usina cujo `AC` não fixa o nível, iguais: com `INI`, o volume inicial da usina (o de `hydros[].storage_hm3` em `boundary_conditions.json`; numa usina marcada `NW`, que começa vazia, o volume que o `UH` resolve; numa usina com `volume_morto_inicial`, esse volume limitado à faixa do estágio 0, que o `UH` põe no lugar do `volume_inicial`, mesmo na usina que ainda enche e começa abaixo do mínimo); com `MED`, o meio do volume útil efetivo no estágio 0. O DECOMP lineariza a evaporação de todos os estágios nesse volume. Usina cujo `AC` fixa o nível (ver `reservoir.min_storage_hm3`): em cada mês em que começa algum estágio com volume do estágio (ver `fitting_window.volume_min_hm3` em `system/hydro_production_models.json`), a média dos volumes desses estágios ponderada pelas horas de cada um, sem sair do intervalo entre o menor e o maior deles, pois o Novomodelo lê a evaporação de um estágio no mês em que ele começa; nos demais meses, inclusive aqueles em que só começam estágios sem volume do estágio de uma usina reservatório, o volume do `EV` acima ou, sem o modelo linear, o `volume_referencia` do `hidr.dat`, limitado à faixa que `reservoir` declara. Essas médias são derivadas pelo bridge, não dado do deck, e arredondadas uma vez nos dígitos de `--json-float-digits`, de modo que o número escrito aqui cai num patamar de área de `system/hydro_geometry.parquet` (ver `volume_hm3` e `area_km2`): ali a área não varia com o volume, e a evaporação linearizada do mês fica a da área nesse volume, também na usina a fio d'água, cujo armazenamento fica travado no `volume_referencia`. Fora das usinas cujo `AC` fixa o nível: sem registro `EV`, ou com o modelo 0, o DECOMP calcula a evaporação fora do PL a partir do volume inicial de cada estágio; o Novomodelo não tem esse modelo, o campo fica ausente (linearização no meio da faixa de armazenamento) e a conversão avisa com `decomp-evaporation-outside-lp`, que não lista as usinas cujo `AC` fixa o nível. Outro modelo, ou o modelo 1 sem `INI` nem `MED`, interrompe a conversão. |
| `hydros[].travel_time_hours` | `dadger.rvN` › `VI` › `duracao` *(condicional: somente quando a usina declara um registro `VI`, está operada e tem um arco de jusante (`downstream_id` não nulo) para o atraso atuar)* | Tempo de viagem da água, em horas, da defluência da usina até a usina de jusante (`VI.duracao`), sem conversão. A água em trânsito que ele representa no início do estudo é semeada em `hydros[].past_defluences` de `boundary_conditions.json`. Uma usina sem `VI` fica com o arco instantâneo (padrão do Novomodelo). |
| `hydros[].diversion.downstream_id` | `hidr.dat` › `desvio`, `dadger.rvN` › `AC` › `DESVIO`, `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `LQ` › `limite_inferior`, `dadger.rvN` › `LQ` › `limite_superior`, `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `CQ` › `tipo` *(condicional: somente quando a vazão desviada da usina pode ser positiva em algum estágio (piso ou teto positivo em `constraints/hydro_bounds.parquet`, de uma RHQ `QDES` de termo único ou de um `desvio` de base sem limite RHQ) e a usina receptora é operada)* | Id Novomodelo da usina que recebe a água desviada: o `codigo_usina_jusante` do primeiro `AC DESVIO` em vigor ou, na falta dele, o `desvio` do `hidr.dat`, a usina para onde o DECOMP envia o `QDES`. Com a usina receptora fora do caso, um piso positivo deixa o bloco nulo e a conversão falha (`hydro-diversion-without-channel`); um teto sem piso é fechado em 0 com aviso (`decomp-diversion-channel-dropped`), e a água fica no rio da própria usina. Uma usina com desvio fechado em [0, 0] em todos os estágios fica com `diversion` nulo. |
| `hydros[].diversion.max_flow_m3s` | `dadger.rvN` › `AC` › `DESVIO`, `hidr.dat` › `desvio` *(condicional: somente quando a vazão desviada da usina pode ser positiva em algum estágio (piso ou teto positivo em `constraints/hydro_bounds.parquet`, de uma RHQ `QDES` de termo único ou de um `desvio` de base sem limite RHQ) e a usina receptora é operada)* | `limite_vazao` do `AC DESVIO` em vigor. Nulo (canal sem limite, como no DECOMP) quando não há `AC DESVIO` com limite, como num `desvio` de base (caso MOXOTÓ → P.AFONSO 4), e quando o limite vale 9 999 999 m³/s ou mais, o valor do DECOMP para canal sem limite (diagnóstico `diversion-channel-unlimited`); os tetos `max_diversion_m3s` de `constraints/hydro_bounds.parquet` continuam valendo em cada estágio. |

### `system/hydro_production_models.json`

**Lê:** `dadger.rvN` (`UH`, `SB`, `CT`, `DP`, `DT`, `AC`, `MP`, `FD`, `FP`), `hidr.dat`, `mlt.dat` (opcional), `polinjus.csv` (opcional), `vazoes.rvN`  
**Quando:** sempre.  
**Esquema:** [production_models.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/production_models.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/hydro/productivity.py`

Uma entrada por usina convertida. As usinas elegíveis, sempre operadas, recebem a FPHA computada pelo Novomodelo, ancorada no volume inicial, ajustada na janela de volume e na faixa de turbinamento do DECOMP e com a faixa de vertimento do ajuste tirada do `mlt.dat`; nos estágios em que o engolimento máximo da usina é nulo, recebem produtibilidade constante nula, como o DECOMP, que não monta a FPHA nesses estágios. Uma usina cujo `AC` fixa o nível (ver `hydros[].reservoir.min_storage_hm3` de `system/hydros.json`) leva, em cada estágio com volume do estágio (ver `fitting_window.volume_min_hm3`), esse volume como volume de referência de todo modelo do estágio e, se elegível, ajusta a FPHA só nesse volume; fora da FPHA, recebe produtibilidade constante com esse volume de referência, num intervalo por trecho de estágios de mesmo volume. Num estágio sem volume do estágio, que só uma usina reservatório tem, ela recebe o modelo de uma usina fora dessa seleção. As demais usinas, incluindo as marcadas `NW` e as usinas auxiliares de acoplamento (ver `hydros[].id` de `system/hydros.json`), recebem produtibilidade constante em um único intervalo que cobre todo o horizonte.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `production_models[].hydro_id` | `dadger.rvN` › `UH` › `codigo_usina` *(derivado)* | Id Novomodelo da usina, na mesma ordem de `system/hydros.json`, inclusive as usinas auxiliares de acoplamento (id `1000 + codigo_usina`). |
| `production_models[].selection_mode` | — *(constante)* | Sempre `stage_ranges`: o modelo é escolhido por intervalo de estágios. |
| `production_models[].stage_ranges[].start_stage_id` | `dadger.rvN` › `MP`, `dadger.rvN` › `FD`, `dadger.rvN` › `AC` › `COTVOL`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX` *(derivado)* | Primeiro estágio (0-based) do intervalo. Um intervalo por trecho de estágios consecutivos com a mesma entrada (modelo, `fpha_config` e `reference_volume`); o primeiro começa em 0. Um estágio de engolimento nulo, uma mudança de `fpha_config` ou, numa usina cujo `AC` fixa o nível (ver `hydros[].reservoir.min_storage_hm3` de `system/hydros.json`), uma mudança do volume do estágio, ou a passagem a um estágio sem ele, abre um intervalo novo. |
| `production_models[].stage_ranges[].end_stage_id` | `dadger.rvN` › `MP`, `dadger.rvN` › `FD`, `dadger.rvN` › `AC` › `COTVOL`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX` *(derivado)* | Último estágio (0-based, inclusivo) do intervalo; nulo no último intervalo, que fica aberto até o fim do horizonte. |
| `production_models[].stage_ranges[].model` | `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `dadger.rvN` › `AC` › `COTVOL`, `hidr.dat` › `produtibilidade_especifica`, `dadger.rvN` › `AC` › `PROESP` *(derivado)* | `fpha` para as usinas com polinômio cota-volume efetivo não nulo e produtibilidade específica positiva no estágio inicial e engolimento e potência nominais efetivos positivos; `constant_productivity` para as demais. É o mesmo critério de `generation.model` em `system/hydros.json`. Numa usina `fpha`, os estágios em que o engolimento máximo da usina é nulo (a soma dos `max_turbined_m3s` por grupo de `constraints/hydro_unit_group_bounds.parquet` ou, para Itaipu, o limite da usina, se menor), por exemplo com todas as máquinas em manutenção (`MP`), recebem `constant_productivity`. |
| `production_models[].stage_ranges[].productivity_mw_per_m3s` | — *(constante; condicional: somente nos estágios de engolimento nulo de uma usina `fpha`)* | Sempre 0.0: a usina não gera nesses estágios, e o Novomodelo não ajusta a FPHA para eles. |
| `production_models[].stage_ranges[].fpha_config.source` | — *(constante; condicional: somente para usinas com modelo `fpha`)* | Sempre `computed`: o Novomodelo ajusta os hiperplanos da FPHA a partir de `system/hydro_geometry.parquet` e `system/tailrace_curves.parquet`. Dos registros `FP` do DECOMP só a janela de volume é convertida (`fitting_window`). |
| `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3` | `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `FP` › `tipo_entrada_janela_volume`, `dadger.rvN` › `FP` › `limite_inferior_janela_volume`, `dadger.rvN` › `FP` › `limite_superior_janela_volume`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `AC` › `COTVOL`, `hidr.dat` › `a0_volume_cota..a4_volume_cota` *(derivado; condicional: somente para usinas com modelo `fpha`)* | Limite inferior da janela de volume do DECOMP no estágio, em hm³: o volume inicial de `UH`, tomado como percentual do volume útil do estágio (faixa efetiva pós `AC VOLMIN`/`VOLMAX`), menos a redução, sem ficar abaixo do `volume_minimo` do estágio. A redução vem do `FP` da própria usina, senão do `FP` 999, senão do padrão do DECOMP: 20 % do volume útil num estágio semanal e 50 % num mensal. Cada registro `FP` vale a partir do seu estágio, em % do volume útil ou em hm³ (campo 8), e um campo em branco mantém o valor em vigor. Fio d'água (`D`) colapsa para `volume_referencia`. Usina cujo `AC` fixa o nível (ver `hydros[].reservoir.min_storage_hm3` de `system/hydros.json`): num estágio com volume do estágio, esse volume, também em `volume_max_hm3`, de modo que o Novomodelo ajusta os hiperplanos num único volume, sem termo de volume, como os do DECOMP para essa usina; num estágio sem ele, a janela acima. O volume do estágio é derivado pelo bridge, não dado do deck, dos registros `AC` em vigor no estágio e do polinômio cota-volume do `hidr.dat` (`a0_volume_cota..a4_volume_cota`, sem `AC COTVOL`), prolongado além da faixa do `hidr.dat` (`volume_minimo` a `volume_maximo`) quando o volume cai fora dela. Com `AC COTVOL` e `AC VOLMIN` igual a `AC VOLMAX`: o volume do `AC`, ponto da curva com a cota do `COTVOL`. Só com `AC COTVOL`: o volume em que o polinômio atinge a cota do `COTVOL`; uma cota a até 0,01 m fora da cota de uma ponta da faixa conta como a dessa ponta, e o volume fica nela. Só com `AC VOLMIN` igual a `AC VOLMAX`: o volume do `AC`, também numa usina a fio d'água, com a cota do polinômio nesse volume. Sem nenhum dos dois: o `volume_referencia` numa usina a fio d'água e nenhum volume numa usina reservatório (`M` ou `S`), cujo estágio fica com o tratamento de uma usina fora dessa seleção. O ponto (volume do `AC`, cota do `COTVOL`) é recusado, e o estágio fica com o volume da regra só com `AC COTVOL`, quando quebra a ordem crescente de cota ou de área da curva de `system/hydro_geometry.parquet`, quando outro ponto de estágio tem o mesmo volume com outra cota ou quando, a mais de 0,01 m da cota do polinômio no volume do `AC`, tira da curva um volume amostrado a mais de 0,1 hm³ dele. O polinômio é prolongado até dez larguras da faixa do `hidr.dat` além de cada ponta, sem descer abaixo do volume 0; a conversão para com `source-field-parse`, nomeando `hidr.dat`, quando o polinômio prolongado não atinge a cota do `COTVOL` nesse trecho, quando o volume do `AC` fica além dele ou quando a cota ou a área (polinômio cota-área do `hidr.dat`) deixa de crescer entre uma ponta da faixa e o volume de estágio mais distante além dela. `UH` e `FP` não são fonte desse volume. |
| `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3` | `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `FP` › `tipo_entrada_janela_volume`, `dadger.rvN` › `FP` › `limite_inferior_janela_volume`, `dadger.rvN` › `FP` › `limite_superior_janela_volume`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `AC` › `COTVOL`, `hidr.dat` › `a0_volume_cota..a4_volume_cota` *(derivado; condicional: somente para usinas com modelo `fpha`)* | Limite superior da janela de volume do DECOMP no estágio, em hm³: o mesmo volume inicial de `volume_min_hm3` mais o acréscimo, sem passar do `volume_maximo` do estágio. O acréscimo se resolve como a redução, pelo campo 11 do `FP`; fio d'água (`D`) colapsa para `volume_referencia`. Usina cujo `AC` fixa o nível (ver `volume_min_hm3`): o mesmo volume do estágio de `volume_min_hm3`, derivado pelo bridge e não dado do deck, com a mesma origem descrita ali; num estágio sem ele, a janela acima. |
| `production_models[].stage_ranges[].fpha_config.spillage_fit_max_m3s` | `mlt.dat`, `hidr.dat` › `posto`, `dadger.rvN` › `AC` › `NUMPOS` *(derivado; condicional: somente para usinas com modelo `fpha` cujo posto tem média de longo termo positiva no `mlt.dat`)* | Limite superior, em m³/s, da faixa de vertimento sobre a qual o Novomodelo ajusta o coeficiente de vertimento dos hiperplanos: o dobro da maior média mensal de longo termo do posto da usina (`posto` do `hidr`, sobreposto por `AC NUMPOS` quando presente, no estágio inicial do intervalo), como no DECOMP. Omitido no posto artificial 300, num posto de média nula e quando o deck não traz `mlt.dat` (diagnóstico `fpha-mlt-absent`): o Novomodelo usa então o dobro do engolimento máximo da usina, o mesmo recurso do DECOMP para média nula. |
| `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s` | `hidr.dat` › `numero_conjuntos_maquinas`, `hidr.dat` › `maquinas_conjunto_1..5`, `hidr.dat` › `vazao_nominal_conjunto_1..5`, `hidr.dat` › `potencia_nominal_conjunto_1..5`, `hidr.dat` › `queda_nominal_conjunto_1..5`, `hidr.dat` › `tipo_turbina`, `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas`, `hidr.dat` › `tipo_perda`, `dadger.rvN` › `AC` › `NUMCON`, `dadger.rvN` › `AC` › `NUMMAQ`, `dadger.rvN` › `AC` › `VAZEFE`, `dadger.rvN` › `AC` › `POTEFE`, `dadger.rvN` › `AC` › `ALTEFE`, `dadger.rvN` › `AC` › `COTVOL`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `dadger.rvN` › `AC` › `PROESP`, `dadger.rvN` › `AC` › `JUSMED`, `dadger.rvN` › `AC` › `PERHID`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `codigo_usina_jusante`, `hidr.dat` › `numero_polinomios_jusante`, `hidr.dat` › `referencia_jusante_k`, `hidr.dat` › `a0_jusante_k..a4_jusante_k`, `hidr.dat` › `posto`, `polinjus.csv` › `hidreletrica_curvajusante · nivel_montante_referencia`, `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · limite_superior_vazao_jusante`, `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0..coeficiente_a4`, `vazoes.rvN` › `previsoes · coluna do posto`, `vazoes.rvN` › `cenarios_gerados · coluna do posto`, `vazoes.rvN` › `probabilidades · probabilidade (estagio terminal)`, `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `DP` › `duracao_patamar`, `dadger.rvN` › `AC` › `NUMJUS`, `dadger.rvN` › `AC` › `NUMPOS`, `dadger.rvN` › `MP` › `manutencao`, `dadger.rvN` › `FD` › `fator` *(derivado; condicional: somente para usinas com modelo `fpha`)* | Limite superior, em m³/s, da faixa de turbinamento sobre a qual o Novomodelo ajusta os hiperplanos no estágio: o limite de turbinamento a priori do DECOMP no estágio, como em `hydros[].generation.max_turbined_m3s`, mas sem o fator `MP` × `FD` nos dois termos, `min(qmaxT, P_inst / ρ_eq)`. É a faixa de vazão turbinada do `eco_fpha_` do DECOMP: uma usina em manutenção mantém os hiperplanos do conjunto completo de máquinas. Para Itaipu (código 66), o limite da usina `T = min(qmaxT, Σ Pdisp_g / ρ_eq)`, com Pdisp_g já reduzido por `MP` × `FD`. O valor muda de estágio quando o cadastro efetivo ou a afluência que a usina não consegue reter mudam. |
| `production_models[].stage_ranges[].reference_volume.volume_hm3` | `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `UH` › `volume_morto_inicial`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `AC` › `COTVOL`, `hidr.dat` › `a0_volume_cota..a4_volume_cota` *(condicional: somente para usinas com modelo `fpha` e, nos intervalos com volume do estágio, para usinas cujo `AC` fixa o nível)* | Volume inicial em hm³: V_min + `volume_inicial`/100 × (V_max − V_min) na faixa efetiva do estágio inicial; fio d'água colapsa para `volume_referencia`. É o mesmo valor de `hydros[].storage_hm3` em `boundary_conditions.json`, o ponto em que o DECOMP ancora a FPHA; numa usina marcada `NW`, que começa vazia, é o volume que o `UH` resolve, e não o 0. Numa usina com `volume_morto_inicial`, é esse volume limitado à faixa do estágio 0, e não o `volume_inicial`, que o DECOMP ignora; na usina que ainda enche o volume morto e começa abaixo do mínimo, é portanto o mínimo da faixa, e não o volume de `hydros[].storage_hm3`. Usina cujo `AC` fixa o nível (ver `hydros[].reservoir.min_storage_hm3` de `system/hydros.json`): em cada intervalo com volume do estágio, inclusive os de engolimento nulo e os de produtibilidade constante de uma usina fora da FPHA, esse volume (ver `fitting_window.volume_min_hm3`), derivado pelo bridge e não dado do deck, com a mesma origem descrita ali. Sem ele, o Novomodelo leria o nível da usina, e o remanso que ela impõe à usina de montante, num ponto padrão da faixa que `system/hydros.json` declara para ela. Num intervalo sem volume do estágio, o valor de uma usina fora dessa seleção: o volume inicial acima num intervalo `fpha` e nenhum num de produtibilidade constante. |

### `system/hydro_geometry.parquet`

**Lê:** `dadger.rvN` (`UH`, `SB`, `CT`, `DP`, `DT`, `AC`), `hidr.dat`  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/converters/fpha.py`

Curva volume → cota → área amostrada em 100 pontos por usina convertida com polinômio cota-volume não nulo (também para as de produtibilidade constante, que servem de referência de remanso); usina a fio d'água contribui um único ponto. Uma usina cujo `AC` fixa o nível (ver `hydros[].reservoir.min_storage_hm3` de `system/hydros.json`), a fio d'água ou não, tem a curva do polinômio do `hidr.dat` sobre a faixa do cadastro, prolongada pelo mesmo polinômio além de cada ponta até o volume de estágio mais distante desse lado, com o volume de cada estágio como ponto da curva e um patamar de área em cada volume de referência mensal da evaporação. Quando a faixa que `hydros.json` escreve para a usina vai além da malha (a usina `NW`, cujo mínimo desce a 0, `hydro-dormant-storage-held`), a curva ganha um ponto em cada extremo não coberto, com a cota e a área do ponto amostrado vizinho, de modo que a geometria cobre a faixa de armazenamento da usina e nenhuma cota lida dentro da malha muda.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `hydro_id` | `dadger.rvN` › `UH` › `codigo_usina` *(derivado)* | Id Novomodelo da usina; usinas com polinômio cota-volume identicamente nulo não têm linhas. |
| `volume_hm3` | `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `AC` › `COTVOL`, `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `dadger.rvN` › `DT` › `dia, mes, ano`, `dadger.rvN` › `DP` › `duracao` *(derivado)* | Malha uniforme de 100 volumes sobre a envoltória de armazenamento (menor `volume_minimo` e maior `volume_maximo` efetivos entre os estágios), a mesma faixa da janela de ajuste da FPHA; faixa degenerada (fio d'água) produz um único ponto. Usina cujo `AC` fixa o nível (ver `hydros[].reservoir.min_storage_hm3` de `system/hydros.json`): a malha cobre a faixa do `hidr.dat`, de `volume_minimo` a `volume_maximo`, sem `AC VOLMIN`/`VOLMAX` nem o colapso a fio d'água, e segue com o mesmo passo além de cada ponta até o volume de estágio mais distante desse lado, sem descer abaixo de 0. O volume de cada estágio (ver `fitting_window.volume_min_hm3` de `system/hydro_production_models.json`) é um ponto da curva, que nada remove: saem da malha os volumes amostrados a menos de 0,1 hm³ dele e os que ficariam fora de ordem de cota com ele (abaixo dele com cota maior, ou acima com cota menor). Cada volume de referência mensal, a média ponderada pelas horas dos volumes dos estágios que começam no mês (numa usina com evaporação, o número que `hydros[].evaporation.reference_volumes_hm3[]` escreve para esse mês), abre um patamar: esse volume V_r e V_r + 0,2 hm³, com a mesma área (ver `area_km2`), e os pontos da malha a menos de 0,1 hm³ do patamar saem; um ponto de estágio fica. Um V_r dentro de um patamar anterior não abre outro; no último ponto dele, estende-o em mais 0,2 hm³. O último ponto de um patamar pode passar do último ponto da malha. Quando a faixa que `hydros.json` escreve para a usina vai além da malha (a usina `NW`, cujo mínimo desce a 0, `hydro-dormant-storage-held`), a curva ganha um ponto em cada extremo não coberto, com a cota e a área do ponto amostrado vizinho, de modo que a geometria cobre a faixa de armazenamento da usina e nenhuma cota lida dentro da malha muda. |
| `height_m` | `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `dadger.rvN` › `AC` › `COTVOL`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX` | Cota de montante do polinômio cota-volume efetivo do estágio inicial (pós `AC COTVOL`, ordem 1..5 do registro mapeada em a0..a4) avaliado em cada volume da malha, truncada em 0. Usina cujo `AC` fixa o nível (ver `volume_hm3`): o polinômio do `hidr.dat`, sem `AC COTVOL`, avaliado em cada volume amostrado, também além da faixa do cadastro; no volume de cada estágio, a cota do estágio, que é a do `AC COTVOL` em vigor no estágio ou, sem ele, a do polinômio nesse volume (ver `fitting_window.volume_min_hm3` de `system/hydro_production_models.json`); num ponto de patamar que não é de estágio, a interpolação linear entre os pontos vizinhos e, além do último ponto, o maior entre o polinômio e a cota do último. |
| `area_km2` | `hidr.dat` › `a0_cota_area..a4_cota_area`, `dadger.rvN` › `AC` › `COTVOL`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX` | Área do reservatório pelo polinômio cota-área do `hidr.dat` avaliado na cota de cada ponto, truncada em 0. `AC COTARE` não é consumido. Num patamar de usina cujo `AC` fixa o nível (ver `volume_hm3`), todos os pontos levam a área da cota no volume V_r que o abre, também um ponto de estágio dentro do patamar ou a menos de 0,1 hm³ dele: a área não varia entre V_r e o último ponto do patamar, e o Novomodelo lê ali inclinação nula da área (ver `hydros[].evaporation.reference_volumes_hm3[]` de `system/hydros.json`). |

### `system/hydro_energy_productivity.parquet`

**Lê:** `dadger.rvN` (`UH`, `SB`, `CT`, `DP`, `DT`, `AC`), `hidr.dat`  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/converters/hydro/productivity.py`

Uma linha padrão por usina convertida com o ρ_eq de geração ancorado no volume inicial (nulo para as usinas FPHA, cujo ρ_eq o Novomodelo calcula) e a produtibilidade de energia armazenada da própria usina, que o Novomodelo acumula na cascata para a energia armazenada da RHE; quando um `AC` faz esta última variar entre estágios, ela vai em uma linha por estágio. Cada usina auxiliar de acoplamento (ver `hydros[].id` de `system/hydros.json`) recebe uma linha padrão de produtibilidade nula.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `hydro_id` | `dadger.rvN` › `UH` › `codigo_usina` *(derivado)* | Id Novomodelo da usina convertida, ou da usina auxiliar de acoplamento (id `1000 + codigo_usina`). |
| `stage_id` | `dadger.rvN` › `AC` › `estagio` *(derivado)* | Nulo na linha padrão de cada usina, que vale para todos os estágios; um estágio 0-based por linha adicional quando um `AC` faz a produtibilidade de energia armazenada variar entre estágios. A variação de queda do ρ_eq de geração entra pelo teto de engolimento em `constraints/hydro_unit_group_bounds.parquet`. |
| `equivalent_productivity_mw_per_m3s` | `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas`, `hidr.dat` › `tipo_perda`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `AC` › `PROESP`, `dadger.rvN` › `AC` › `COTVOL`, `dadger.rvN` › `AC` › `JUSMED`, `dadger.rvN` › `AC` › `PERHID`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX` | ρ_eq = ρ_esp × h_líq, com a cota de montante avaliada no volume inicial da usina (o ponto em que o DECOMP ancora a FPHA), menos `canal_fuga_medio` e a perda hidráulica (`tipo_perda` 1 = percentual, 2 = metros), queda líquida truncada em 0; todos os cadastrais são os efetivos do estágio inicial (`AC` aplicados). Polinômio cota-volume nulo gera aviso e ρ_eq = 0. Nulo nas linhas por estágio e para as usinas FPHA. |
| `reference_outflow_m3s` | — *(sempre nulo)* | Sempre nulo: o ρ_eq é uma constante, sem vazão de referência. |
| `specific_productivity_mw_per_m3s_per_m` | — *(sempre nulo)* | Sempre nulo: a produtibilidade específica das usinas FPHA é emitida em `system/hydros.json`. |
| `integrated_equivalent_productivity_mw_per_m3s` | `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas`, `hidr.dat` › `tipo_perda`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `AC` › `PROESP`, `dadger.rvN` › `AC` › `COTVOL`, `dadger.rvN` › `AC` › `JUSMED`, `dadger.rvN` › `AC` › `PERHID`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX` | Produtibilidade de energia armazenada da própria usina em cada estágio: para reservatório (regulação `M` ou `S`), `ρ_esp × (cota média entre `volume_minimo` e `volume_maximo` − `canal_fuga_medio` − perda hidráulica)`, com a média calculada pela integral exata do polinômio cota-volume; para fio d'água (`D`), a queda no `volume_referencia`; queda líquida truncada em 0 e cadastrais efetivos do estágio (`AC` aplicados). Na linha padrão quando constante no horizonte, senão nas linhas por estágio. Sempre preenchida, porque a integral do Novomodelo sobre a tabela VHA ignora os `AC` por estágio e integra também as usinas `D`. |

### `system/tailrace_curves.parquet`

**Lê:** `polinjus.csv` (opcional), `dadger.rvN` (`UH`, `SB`, `CT`)  
**Quando:** somente quando o índice LIBs (ou o registro `FJ`) aponta o arquivo de curvas de jusante e ao menos um segmento pertence a uma usina operada  
**Código:** `src/novomodelo_bridge/decomp/converters/fpha.py`

Famílias de curvas de nível de jusante por usina (uma linha por segmento polinomial), copiadas do `polinjus.csv` para as usinas convertidas e ordenadas por id Novomodelo, família e segmento; segmentos de usinas não convertidas são descartados.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `hydro_id` | `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · codigo_usina`, `dadger.rvN` › `UH` › `codigo_usina` *(derivado)* | Id Novomodelo da usina do segmento; códigos ausentes do conjunto convertido são descartados. |
| `family_id` | `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · indice_familia` *(derivado)* | Índice da família de curvas, copiado do `polinjus.csv`. |
| `downstream_reference_level_m` | `polinjus.csv` › `hidreletrica_curvajusante · nivel_montante_referencia` | Nível de montante de referência da família (metros), trazido para cada segmento da família; em branco vira nulo. |
| `segment_id` | `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · indice_polinomio` *(derivado)* | Índice do polinômio dentro da família, copiado do `polinjus.csv`. |
| `outflow_min_m3s` | `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · limite_inferior_vazao_jusante` | Limite inferior de vazão de jusante do segmento, sem conversão. |
| `outflow_max_m3s` | `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · limite_superior_vazao_jusante` | Limite superior de vazão de jusante do segmento, sem conversão. |
| `coefficient_0` | `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0` | Coeficiente a0 do polinômio vazão → nível de jusante, sem conversão. |
| `coefficient_1` | `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a1` | Coeficiente a1 do polinômio vazão → nível de jusante, sem conversão. |
| `coefficient_2` | `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a2` | Coeficiente a2 do polinômio vazão → nível de jusante, sem conversão. |
| `coefficient_3` | `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a3` | Coeficiente a3 do polinômio vazão → nível de jusante, sem conversão. |
| `coefficient_4` | `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a4` | Coeficiente a4 do polinômio vazão → nível de jusante, sem conversão. |

### `system/non_controllable_sources.json`

**Lê:** `dadger.rvN` (`PQ`, `SB`, `UH`, `CT`, `DP`, `DT`), `renovaveis*` (opcional)  
**Quando:** sempre.  
**Esquema:** [non_controllable_sources.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/non_controllable_sources.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/ncs.py`

Uma fonte não controlável por série `PQ` (par submercado + nome), mais um parque por `codigo_pee` do arquivo de renováveis quando presente; todas must-run, pois a geração é abatida da carga na origem.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `non_controllable_sources[].id` | `dadger.rvN` › `PQ` › `codigo_submercado, nome`, `renovaveis*` › `PEE-GER-PER-PAT-CEN · codigo_pee`, `renovaveis*` › `PEE-GER-PER-PAT · codigo_pee` *(derivado)* | Séries `PQ` ordenadas por (`codigo_submercado`, `nome`) recebem ids 0-based densos; os parques `PEE` continuam a numeração em ordem crescente de `codigo_pee`. |
| `non_controllable_sources[].name` | `dadger.rvN` › `PQ` › `nome, codigo_submercado`, `renovaveis*` › `PEE-CAD · nome_pee`, `renovaveis*` › `PEE-SUBM · codigo_submercado` *(derivado)* | `{nome}_{codigo_submercado}` para `PQ`; `{nome_pee}_{codigo_submercado}` para os parques (`PEE_{codigo}` sem cadastro de nome). |
| `non_controllable_sources[].operational_start_date` | `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado)* | Data de início do estudo. |
| `non_controllable_sources[].bus_id` | `dadger.rvN` › `PQ` › `codigo_submercado`, `renovaveis*` › `PEE-SUBM · codigo_submercado` | Barra do submercado da série; parques resolvem pelo cartão `PEE-SUBM`. |
| `non_controllable_sources[].max_generation_mw` | `dadger.rvN` › `PQ` › `geracao`, `renovaveis*` › `PEE-GER-PER-PAT-CEN · geracao`, `renovaveis*` › `PEE-GER-PER-PAT · geracao` | Maior geração por patamar (`geracao_k`, em branco lido como 0) em todos os estágios, após preencher estágios não declarados com o último declarado (estágio 1 obrigatório). Parques: o valor modal entre cenários de cada (estágio, patamar), com aviso se os cenários divergirem. O perfil por estágio e patamar vai para as estatísticas e fatores de NCS. |
| `non_controllable_sources[].allow_curtailment` | `renovaveis*` › `PEE-CONFIG-PER · estado_operacao` *(derivado)* | Séries `PQ`: sempre `false`, porque a geração é abatida da carga na origem e fica fixada na disponibilidade. Parques: `true` quando o estado de operação é `centralizado` (o Novomodelo pode cortar a geração, com o valor informado como limite máximo) e `false` em qualquer outro estado, como `fixo`. O estado vale para todos os estágios do parque; um parque com mais de um estado interrompe a conversão, e um parque com geração sem estado é convertido sem corte, com aviso. |

### `system/pumping_stations.json`

**Lê:** `dadger.rvN` (`UE`, `SB`, `UH`, `CT`, `DP`, `DT`)  
**Quando:** sempre.  
**Esquema:** [pumping_stations.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/pumping_stations.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/network.py`

Uma estação de bombeamento por registro `UE` (1:1); a água é elevada da usina de jusante para a de montante, ambas obrigatoriamente operadas. Sem `UE`, lista vazia.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `pumping_stations[].id` | `dadger.rvN` › `UE` › `codigo_usina` *(derivado)* | O próprio `codigo_usina` de `UE`; os termos `QBOM` de `CQ` e `VBOM` de `CV` nomeiam a estação pelo mesmo código. Um deck que declare o mesmo código em dois registros `UE` interrompe a conversão. |
| `pumping_stations[].name` | `dadger.rvN` › `UE` › `nome_usina` | Nome da estação sem espaços laterais. |
| `pumping_stations[].operational_start_date` | `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado)* | Data de início do estudo. |
| `pumping_stations[].bus_id` | `dadger.rvN` › `UE` › `codigo_submercado` | Barra do submercado declarado, que paga o consumo do bombeamento. |
| `pumping_stations[].source_hydro_id` | `dadger.rvN` › `UE` › `codigo_usina_jusante` | Id da usina de jusante (de onde a água é retirada), pelo mapa de ids de `UH`. |
| `pumping_stations[].destination_hydro_id` | `dadger.rvN` › `UE` › `codigo_usina_montante` | Id da usina de montante (que recebe a água bombeada), pelo mapa de ids de `UH`. |
| `pumping_stations[].consumption_mw_per_m3s` | `dadger.rvN` › `UE` › `taxa_consumo` | Taxa de consumo de energia por vazão bombeada, sem conversão. |
| `pumping_stations[].flow.min_m3s` | `dadger.rvN` › `UE` › `vazao_minima_bombeavel` | Vazão mínima bombeável, sem conversão. |
| `pumping_stations[].flow.max_m3s` | `dadger.rvN` › `UE` › `vazao_maxima_bombeavel` | Vazão máxima bombeável, sem conversão. |

### `system/energy_contracts.json`

**Lê:** `dadger.rvN` (`CI`, `CE`, `SB`, `UH`, `CT`, `DP`, `DT`)  
**Quando:** somente quando `dadger` declara ao menos um contrato `CI`/`CE` real (linha com nome ou com algum limite não nulo)  
**Esquema:** [energy_contracts.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/energy_contracts.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/contracts.py`

Contratos de importação (`CI`) e exportação (`CE`) de energia com os valores do estágio 1; uma linha sem nome e com todos os limites nulos é um placeholder e é ignorada. O `fator_perdas` não tem contraparte no Novomodelo e gera apenas um aviso.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `contracts[].id` | `dadger.rvN` › `CI` › `numero_contrato`, `dadger.rvN` › `CE` › `numero_contrato` *(derivado)* | Id 0-based denso: importações antes de exportações, cada grupo em ordem crescente de `numero_contrato`. `CI` e `CE` numeram os contratos num só índice, e um número declarado por um `CI` e por um `CE` interrompe a conversão, como no DECOMP. |
| `contracts[].name` | `dadger.rvN` › `CI` › `nome_contrato`, `dadger.rvN` › `CE` › `nome_contrato` | Nome do contrato sem espaços laterais; `CI {numero}` ou `CE {numero}` quando em branco. |
| `contracts[].operational_start_date` | `dadger.rvN` › `DT` › `dia, mes, ano` *(derivado)* | Data de início do estudo; todo contrato é sempre ativo (`entry_stage_id`/`exit_stage_id` omitidos). |
| `contracts[].bus_id` | `dadger.rvN` › `CI` › `codigo_submercado`, `dadger.rvN` › `CE` › `codigo_submercado` | Barra do submercado declarado. |
| `contracts[].type` | — *(derivado)* | `import` para registros `CI`, `export` para registros `CE`. |
| `contracts[].price_per_mwh` | `dadger.rvN` › `CI` › `custo`, `dadger.rvN` › `CE` › `custo`, `dadger.rvN` › `DP` › `duracao` | `custo_k` do estágio 1 ponderado pelas horas de patamar; negativo nas exportações (receita), positivo nas importações. |
| `contracts[].limits.min_mw` | `dadger.rvN` › `CI` › `limite_inferior`, `dadger.rvN` › `CE` › `limite_inferior`, `dadger.rvN` › `DP` › `duracao` | `limite_inferior_k` do estágio 1 ponderado pelas horas de patamar (em branco lido como 0). |
| `contracts[].limits.max_mw` | `dadger.rvN` › `CI` › `limite_superior`, `dadger.rvN` › `CE` › `limite_superior`, `dadger.rvN` › `DP` › `duracao` | `limite_superior_k` do estágio 1 ponderado pelas horas de patamar (em branco lido como 0). |

### `scenarios/inflow_seasonal_stats.parquet`

**Lê:** `dadger.rvN` (`SB`, `CT`, `UH`, `DP`, `DT`)  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/scenarios.py`

Tabela identidade (média 0, desvio 1) por usina hidráulica e estágio: sob a convenção de vazões explícitas, o ruído padronizado é a própria vazão incremental de `external_inflow_scenarios.parquet`.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `hydro_id` | `dadger.rvN` › `UH` › `codigo_usina` *(derivado)* | O próprio `codigo_usina` das usinas convertidas (registros `UH` com `volume_inicial` preenchido ou marcados `NW`). Com cortes de fronteira a importar, seguem-se as usinas auxiliares de acoplamento (ver `hydros[].id` de `system/hydros.json`), com id `1000 + codigo_usina` e as mesmas linhas identidade. |
| `stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | Índice 0-based do estágio do calendário operativo (`estagio` − 1); uma linha por usina e estágio. |
| `mean_m3s` | — *(constante)* | Sempre 0.0: média nula da convenção identidade, para que a vazão externa entre sem deslocamento. |
| `std_m3s` | — *(constante)* | Sempre 1.0: desvio unitário da convenção identidade, evitando a patologia de desvio zero no leque terminal. |

### `scenarios/external_inflow_scenarios.parquet`

**Lê:** `vazoes.rvN`, `hidr.dat`, `dadger.rvN` (`SB`, `CT`, `UH`, `DP`, `DT`, `AC`, `CX`), `cortesh.dat` (opcional)  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/scenarios.py`

Árvore explícita de vazões incrementais por usina: o tronco determinístico (`previsoes`, uma coluna por estágio semanal) e o leque terminal (`cenarios_gerados`, uma coluna por cenário no último estágio). Com cortes de fronteira a importar, acrescenta a vazão das usinas auxiliares de acoplamento (ver `hydros[].id` de `system/hydros.json`).

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `stage_id` | `vazoes.rvN` › `previsoes · estagio`, `vazoes.rvN` › `cenarios_gerados · estagio` *(derivado)* | `estagio` − 1. As previsões devem cobrir exatamente os estágios semanais e os cenários gerados devem estar todos no estágio terminal; caso contrário a conversão falha. |
| `scenario_id` | `vazoes.rvN` › `cenarios_gerados · cenario` *(derivado)* | 0 em todo estágio do tronco; `cenario` − 1 no estágio terminal. |
| `hydro_id` | `dadger.rvN` › `UH` › `codigo_usina` *(derivado)* | O próprio `codigo_usina` das usinas convertidas. Com cortes de fronteira a importar, seguem-se as usinas auxiliares de acoplamento, com id `1000 + codigo_usina`. |
| `value_m3s` | `vazoes.rvN` › `previsoes · coluna do posto`, `vazoes.rvN` › `cenarios_gerados · coluna do posto`, `vazoes.rvN` › `previsoes_com_postos_artificiais · coluna do posto`, `vazoes.rvN` › `cenarios_calculados_com_postos_artificiais · coluna do posto`, `hidr.dat` › `posto`, `dadger.rvN` › `AC` › `NUMPOS · codigo_posto`, `dadger.rvN` › `AC` › `NPOSNW · codigo_posto`, `dadger.rvN` › `UH` › `configuracao_newave`, `cortesh.dat` › `codigos das usinas do corte`, `dadger.rvN` › `CX` › `codigo_newave, codigo_decomp` | Vazão incremental lida diretamente da coluna do posto da usina (`posto` do `hidr`, sobreposto por `AC NUMPOS` quando presente, avaliado no estágio inicial), sem subtração de montante: o arquivo de vazões do DECOMP já é incremental. Um `AC NUMPOS` que varia ao longo do horizonte gera aviso e usa o posto do estágio inicial. Exceção: as usinas marcadas `NW` e a primeira usina operada a jusante de cada uma (o absorvedor) formam um grupo. Se, em toda linha pareada (`previsoes` com `previsoes_com_postos_artificiais` por `estagio`; `cenarios_gerados` com `cenarios_calculados_com_postos_artificiais` por `estagio` e `cenario`), a vazão de operação do absorvedor difere da soma das vazões de acoplamento do grupo em até 1 m³/s e cada usina `NW` tem vazão de operação de no máximo 1 m³/s em valor absoluto, o grupo divide a vazão como o NEWAVE: cada usina `NW` leva a vazão da coluna do seu posto de acoplamento (`AC NPOSNW`, senão `AC NUMPOS`, senão o `posto` do `hidr`, cada um no último estágio) e o absorvedor leva a própria vazão de operação menos a soma dessas vazões. Se a condição falha em alguma linha, o grupo inteiro mantém a vazão de operação e a conversão emite o aviso `decomp-nw-inflow-split-fallback`. Uma usina `NW` sem usina operada a jusante mantém a vazão de operação e consta do mesmo aviso. Uma usina auxiliar de acoplamento leva 0 em todo estágio do tronco; no último estágio leva, por cenário, `y − x + C`: `y` é a coluna do posto de acoplamento da usina em `cenarios_calculados_com_postos_artificiais` (a vazão que a linha do corte lê), `x` a vazão que o caso carrega para ela (0 para uma usina do corte fora do caso) e `C` a menor constante que mantém o valor não negativo, descontada no RHS dos cortes. Os códigos das usinas do corte vêm do `cortesh.dat`, e os componentes do `CX` decidem qual usina leva a linha de um complexo. |

### `scenarios/load_seasonal_stats.parquet`

**Lê:** `dadger.rvN` (`DP`, `SB`, `CT`, `UH`, `DT`, `RI`), `hidr.dat`  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/load.py`

Uma linha por barra (inclusive a barra de transbordo `IV`) e estágio, com a carga média do estágio e desvio zero: a carga do DECOMP é determinística.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `bus_id` | `dadger.rvN` › `SB` › `codigo_submercado` *(derivado)* | O `codigo_submercado` de cada `SB` e a barra de transbordo `IV` (id 6), criada pelo conversor e ausente do `DP`, em ordem crescente de id. |
| `stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | Índice 0-based do estágio (`estagio` − 1); o número de patamares do `DP` deve coincidir com o calendário. |
| `mean_mw` | `dadger.rvN` › `DP` › `carga`, `dadger.rvN` › `DP` › `duracao`, `dadger.rvN` › `RI` › `carga_ande`, `hidr.dat` › `submercado` | Média do estágio ponderada pelas horas dos patamares, `Σ_b carga_b·duracao_b / Σ_b duracao_b`; campo de carga em branco lê 0. Quando Itaipu é operada e o `RI` declara `carga_ande`, esse valor por patamar (herdado adiante entre estágios) soma-se à carga `DP` do submercado de Itaipu (`submercado` do `hidr`); uma barra sem linha no `DP` recebe 0. |
| `std_mw` | — *(constante)* | Sempre 0.0: a carga do DECOMP é determinística, sem espalhamento estocástico. |

### `scenarios/load_factors.json`

**Lê:** `dadger.rvN` (`DP`, `SB`, `CT`, `UH`, `DT`, `RI`), `hidr.dat`  
**Quando:** sempre.  
**Esquema:** [load_factors.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/load_factors.schema.json) · **Código:** `src/novomodelo_bridge/decomp/load.py`

Perfil por patamar da carga de cada (barra, estágio) com carga positiva; um par de média zero (submercado fictício, barra `IV`) não recebe entrada.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `load_factors[].bus_id` | `dadger.rvN` › `SB` › `codigo_submercado` *(derivado)* | Id da barra do submercado (o `codigo_submercado` de `SB`), o mesmo de `load_seasonal_stats.parquet`; entradas ordenadas por (barra, estágio). |
| `load_factors[].stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | Índice 0-based do estágio (`estagio` − 1). |
| `load_factors[].block_factors[].block_id` | `dadger.rvN` › `DP` › `numero_patamares` *(derivado)* | Índice 0-based do patamar, de 0 a `numero_patamares` − 1, na ordem dos campos `carga`. |
| `load_factors[].block_factors[].factor` | `dadger.rvN` › `DP` › `carga`, `dadger.rvN` › `DP` › `duracao`, `dadger.rvN` › `RI` › `carga_ande` | `carga_b / média do estágio`, com a mesma carga por patamar (inclusive `carga_ande` somada à barra de Itaipu) usada em `mean_mw`; a invariante `Σ_b fator_b·duracao_b = horas do estágio` é verificada e uma violação aborta a conversão. |

### `scenarios/external_load_scenarios.parquet`

**Lê:** `dadger.rvN` (`DP`, `SB`, `CT`, `UH`, `DT`, `RI`), `hidr.dat`, `vazoes.rvN`  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/scenarios.py`

Carga determinística replicada nas colunas de cenário da biblioteca de vazões (uma no tronco, a largura do leque no estágio terminal), para que toda classe estocástica seja externa com `scenario_id` coerente.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | Índice 0-based do estágio, herdado de `load_seasonal_stats.parquet`; linhas ordenadas por (estágio, cenário, barra). |
| `scenario_id` | `vazoes.rvN` › `probabilidades · cenario` *(derivado)* | 0 em todo estágio do tronco; 0..N−1 no estágio terminal, com N igual ao número de cenários com probabilidade declarada para o último estágio em `vazoes`. |
| `bus_id` | `dadger.rvN` › `SB` › `codigo_submercado` *(derivado)* | O mesmo id de `load_seasonal_stats.parquet`, incluindo a barra de transbordo `IV` (com carga zero). |
| `value_mw` | `dadger.rvN` › `DP` › `carga`, `dadger.rvN` › `DP` › `duracao`, `dadger.rvN` › `RI` › `carga_ande`, `hidr.dat` › `submercado` | O valor de `mean_mw` de `load_seasonal_stats.parquet` (média do estágio ponderada pelas horas dos patamares, com `carga_ande` somada à barra de Itaipu), repetido sem alteração em cada coluna de cenário do estágio. |

### `scenarios/non_controllable_stats.parquet`

**Lê:** `dadger.rvN` (`PQ`, `SB`, `CT`, `UH`, `DP`, `DT`), `renovaveis*` (opcional)  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/converters/ncs.py`

Fração de disponibilidade por fonte não controlável (séries `PQ` e parques `PEE` de `renovaveis`) e estágio, com desvio zero.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `ncs_id` | `dadger.rvN` › `PQ` › `codigo_submercado`, `dadger.rvN` › `PQ` › `nome`, `renovaveis*` › `PEE-GER-PER-PAT-CEN · codigo_pee`, `renovaveis*` › `PEE-GER-PER-PAT · codigo_pee` *(derivado)* | Id 0-based denso: séries `PQ` ordenadas por (`codigo_submercado`, `nome`), seguidas dos parques `PEE` com geração declarada, em ordem crescente de `codigo_pee`. |
| `stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | Índice 0-based do estágio; uma linha por fonte e estágio do calendário. |
| `mean` | `dadger.rvN` › `PQ` › `geracao`, `dadger.rvN` › `PQ` › `estagio`, `dadger.rvN` › `DP` › `duracao`, `renovaveis*` › `PEE-GER-PER-PAT-CEN · geracao`, `renovaveis*` › `PEE-GER-PER-PAT · geracao` | Média do estágio ponderada pelas horas dos patamares dividida pela maior geração da série em todo o horizonte (o `max_generation_mw` da fonte); estágios não declarados herdam o anterior e o estágio 1 é obrigatório. Limitada a 1.0 pela tolerância do novomodelo; série de máximo zero lê 0. A geração `PEE` é lida do valor modal entre cenários, com aviso se divergirem. |
| `std` | — *(constante)* | Sempre 0.0: a geração não simulada do DECOMP é determinística. |

### `scenarios/non_controllable_factors.json`

**Lê:** `dadger.rvN` (`PQ`, `SB`, `CT`, `UH`, `DP`, `DT`), `renovaveis*` (opcional)  
**Quando:** sempre.  
**Esquema:** [non_controllable_factors.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/non_controllable_factors.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/ncs.py`

Perfil por patamar de cada fonte não controlável nos estágios de média positiva; um estágio de média zero não recebe entrada.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `non_controllable_factors[].ncs_id` | `dadger.rvN` › `PQ` › `codigo_submercado`, `dadger.rvN` › `PQ` › `nome`, `renovaveis*` › `PEE-GER-PER-PAT-CEN · codigo_pee`, `renovaveis*` › `PEE-GER-PER-PAT · codigo_pee` *(derivado)* | O mesmo id de `non_controllable_stats.parquet`: séries `PQ` ordenadas por (`codigo_submercado`, `nome`) e depois os parques `PEE` por `codigo_pee`. |
| `non_controllable_factors[].stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | Índice 0-based do estágio. |
| `non_controllable_factors[].block_factors[].block_id` | `dadger.rvN` › `DP` › `numero_patamares` *(derivado)* | Índice 0-based do patamar, na ordem dos campos `geracao` do `PQ` ou do `patamar` do `PEE-GER-PER-PAT-CEN` / `PEE-GER-PER-PAT`. |
| `non_controllable_factors[].block_factors[].factor` | `dadger.rvN` › `PQ` › `geracao`, `dadger.rvN` › `DP` › `duracao`, `renovaveis*` › `PEE-GER-PER-PAT-CEN · geracao`, `renovaveis*` › `PEE-GER-PER-PAT · geracao` | `geracao_b / média do estágio` por patamar; a invariante `Σ_b fator_b·duracao_b = horas do estágio` é verificada. Um patamar sem geração sob média positiva recebe fator 0. |

### `scenarios/external_ncs_scenarios.parquet`

**Lê:** `dadger.rvN` (`PQ`, `SB`, `CT`, `UH`, `DP`, `DT`), `renovaveis*` (opcional), `vazoes.rvN`  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/scenarios.py`

Disponibilidade determinística das fontes não controláveis replicada nas colunas de cenário da biblioteca de vazões (uma no tronco, a largura do leque no estágio terminal), para que toda classe estocástica seja externa com `scenario_id` coerente.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | Índice 0-based do estágio, herdado de `non_controllable_stats.parquet`; linhas ordenadas por (estágio, cenário, fonte). |
| `scenario_id` | `vazoes.rvN` › `probabilidades · cenario` *(derivado)* | 0 em todo estágio do tronco; 0..N−1 no estágio terminal, com N igual ao número de cenários com probabilidade declarada para o último estágio em `vazoes`. |
| `ncs_id` | `dadger.rvN` › `PQ` › `codigo_submercado`, `dadger.rvN` › `PQ` › `nome`, `renovaveis*` › `PEE-GER-PER-PAT-CEN · codigo_pee`, `renovaveis*` › `PEE-GER-PER-PAT · codigo_pee` *(derivado)* | O mesmo id de `non_controllable_stats.parquet`. |
| `availability_factor` | `dadger.rvN` › `PQ` › `geracao`, `dadger.rvN` › `DP` › `duracao`, `renovaveis*` › `PEE-GER-PER-PAT-CEN · geracao`, `renovaveis*` › `PEE-GER-PER-PAT · geracao` | O valor de `mean` de `non_controllable_stats.parquet` (fração de disponibilidade do estágio), repetido sem alteração em cada coluna de cenário do estágio. |

### `constraints/hydro_bounds.parquet`

**Lê:** `dadger.rvN` (`UH`, `SB`, `CT`, `DP`, `DT`, `AC`, `RQ`, `VE`, `TI`, `VM`, `DF`, `RE`, `LU`, `FU`, `FT`, `FI`, `HQ`, `LQ`, `CQ`, `HV`, `LV`, `CV`, `MP`, `FD`), `hidr.dat`, `polinjus.csv` (opcional), `vazoes.rvN`, `dadgnl.rvN` (opcional) (`GL`, `TG`)  
**Quando:** somente quando ao menos uma contribuição de limite é produzida (RQ/UH, VE, TI, taxa de enchimento VM, defluência mínima de enchimento DF, faixa de armazenamento por estágio, trava do armazenamento de usina a fio d'água cujo `AC` fixa o nível, restrição RE/RHQ/RHV de termo único, canal de desvio de base, ou limite de turbinamento e potência disponível de Itaipu)  
**Código:** `src/novomodelo_bridge/decomp/converters/bounds.py`

Sobrescritas por (usina, estágio, patamar) dos limites declarados em `system/hydros.json`. Toda contribuição (defluência mínima RQ/UH, faixa de armazenamento por estágio, trava do armazenamento no `volume_referencia`, volume de espera VE, irrigação TI, taxa de enchimento VM, restrições RE/RHQ/RHV de termo único e coeficiente ±1, canal de desvio de base, limite de turbinamento de Itaipu) é interseccionada por eixo (máximo dos pisos, mínimo dos tetos) e cada célula vira uma única linha; um estágio com contribuição por patamar é materializado em uma linha por patamar, sem linha-base. `FT`/`FI` entram só para decidir se uma `RE` tem termo único. Um piso acima do teto: em turbinamento, geração e defluência, ambos ficam como no deck, com o aviso `decomp-bound-floor-above-ceiling` (o DECOMP viola o que for mais barato e o Novomodelo cobra a violação), ou o piso é reduzido ao teto sem diagnóstico dentro da precisão escrita do deck; em armazenamento, cujo piso o Novomodelo impõe como limite do volume da usina, o piso é reduzido ao teto sem diagnóstico dentro dessa precisão e, além dela, a conversão para com `source-field-parse`, nomeando os registros; em vertimento e desvio, que o Novomodelo impõe dos dois lados, a conversão para com `source-field-parse`, nomeando os registros. Um piso mantido assim que também passa do máximo declarado da usina leva só esse aviso, sem `hydro-bounds-floor-above-declared-capacity`.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `hydro_id` | `dadger.rvN` › `UH` › `codigo_usina` *(derivado)* | Id Novomodelo da usina; linhas ordenadas por usina, estágio e patamar. |
| `stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | Índice 0-based do estágio no calendário operativo (`estagio` − 1); os registros com trio mês/semana/ano (`AC`) e os limites por `estagio` (`LU`/`LQ`/`LV`, `VE`, `TI`) são resolvidos para esse índice. |
| `block_id` | `dadger.rvN` › `DP` › `numero_patamares` *(derivado)* | Nulo na linha-base (vale para todos os patamares); 0..n−1 quando algum contribuinte do eixo naquele estágio é por patamar (`LU`/`LQ` por patamar): então todos os patamares do estágio são materializados. O piso `RQ`/`UH` de defluência é por estágio (linha-base). Os eixos de armazenamento e retirada de água são sempre de estágio. |
| `min_outflow_m3s` | `dadger.rvN` › `UH` › `vazao_defluente_minima`, `dadger.rvN` › `UH` › `codigo_ree`, `dadger.rvN` › `DF` › `codigo_usina`, `dadger.rvN` › `DF` › `vazao_defluente_minima`, `dadger.rvN` › `RQ` › `codigo_ree`, `dadger.rvN` › `RQ` › `vazao`, `hidr.dat` › `vazao_minima_historica`, `dadger.rvN` › `AC` › `VAZMIN`, `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `LQ` › `limite_inferior`, `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `CQ` › `tipo`, `dadger.rvN` › `CQ` › `coeficiente`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `codigo_usina_jusante`, `dadger.rvN` › `AC` › `NUMJUS` | Piso de defluência: a `vazao_defluente_minima` do `UH` (fixa em todos os estágios) ou, na sua ausência, o percentual por estágio do `RQ` da REE da usina (`vazao_1` → estágio 0, `vazao_2` → estágio 1, …; um estágio em branco, ou além do registro, lê o padrão de 80 % do manual, seção 3.4.6.14) aplicado à `vazao_minima_historica` efetiva (`AC VAZMIN`), um piso por (usina, estágio); valores não positivos não geram linha. Durante o enchimento do volume morto, o piso `vazao_defluente_minima` do `DF` de cada estágio até a entrada da usina em operação junta-se aos demais pisos e o maior prevalece; uma posição em branco ou nula não gera piso. Um piso `QDEF` de RHQ de termo único (`LQ` limite inferior por patamar, herdado entre estágios) coexiste e o maior piso prevalece. O piso padrão `RQ`/`UH` é liberado para as usinas a fio d'água desde a cabeceira até (exclusive) o primeiro reservatório da cascata (`tipo_regulacao` M ou S; jusante efetiva `codigo_usina_jusante` com `AC NUMJUS`): essas usinas não recebem piso `RQ`/`UH`. Uma janela `QDEF` de RHQ é uma restrição declarada pelo usuário e não é liberada — continua valendo. |
| `max_outflow_m3s` | `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `HQ` › `estagio_inicial`, `dadger.rvN` › `HQ` › `estagio_final`, `dadger.rvN` › `LQ` › `limite_superior`, `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `CQ` › `tipo`, `dadger.rvN` › `CQ` › `coeficiente` | Teto de defluência de uma RHQ de termo único sobre `QDEF` com coeficiente ±1: `limite_superior` do `LQ` por patamar, herdado entre estágios dentro de [`estagio_inicial`, `estagio_final`]; coeficiente −1 troca e inverte os lados. RHQ com vários termos ou coeficiente diferente de ±1 vira restrição genérica, assim como duas RHQ de termo único sobre a mesma variável da mesma usina cujos limites não têm valor comum num mesmo estágio e patamar. |
| `min_turbined_m3s` | `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `LQ` › `limite_inferior`, `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `CQ` › `tipo`, `dadger.rvN` › `CQ` › `coeficiente` | Piso de turbinamento de uma RHQ de termo único sobre `QTUR`: `limite_inferior` do `LQ` por patamar, herdado entre estágios. Acima do máximo declarado da usina, fica como no deck, com o aviso `hydro-bounds-floor-above-declared-capacity` (ou só com `decomp-bound-floor-above-ceiling`, se também estiver acima de um teto do estágio): o Novomodelo cobra o que falta como violação. |
| `max_turbined_m3s` | `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `LQ` › `limite_superior`, `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `CQ` › `tipo`, `dadger.rvN` › `CQ` › `coeficiente`, `hidr.dat` › `maquinas_conjunto_1..5`, `hidr.dat` › `vazao_nominal_conjunto_1..5`, `hidr.dat` › `potencia_nominal_conjunto_1..5`, `hidr.dat` › `queda_nominal_conjunto_1..5`, `dadger.rvN` › `AC` › `ALTEFE`, `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0..coeficiente_a4`, `vazoes.rvN` › `previsoes · coluna do posto`, `dadger.rvN` › `MP` › `manutencao`, `dadger.rvN` › `FD` › `fator` | Teto de turbinamento de uma RHQ de termo único sobre `QTUR`: `limite_superior` do `LQ` por patamar. Para Itaipu (código 66), também o limite da usina por estágio, `T = min(qmaxT, Σ Pdisp_g / ρ_eq)`: qmaxT como em `generation.max_turbined_m3s` de `system/hydros.json`, aqui sem o fator `MP` × `FD`, e Pdisp_g a potência de cada conjunto × `MP` × `FD` da sua frequência; emitido em todos os estágios, mesmo quando iguala a soma dos tetos dos grupos. Vale o menor dos tetos; acima do `generation.max_turbined_m3s` declarado da usina, é reduzido ao declarado (o Novomodelo rejeita um teto acima da capacidade), com o diagnóstico `hydro-bounds-clamped-to-declared-capacity` quando a diferença passa da precisão escrita do deck (1e-6 relativo ao declarado). |
| `min_generation_mw` | `dadger.rvN` › `RE` › `codigo_restricao`, `dadger.rvN` › `RE` › `estagio_inicial`, `dadger.rvN` › `RE` › `estagio_final`, `dadger.rvN` › `LU` › `limite_inferior`, `dadger.rvN` › `FU` › `codigo_usina`, `dadger.rvN` › `FU` › `coeficiente`, `dadger.rvN` › `FT` › `coeficiente`, `dadgnl.rvN` › `GL` › `geracao`, `dadgnl.rvN` › `TG` › `inflexibilidade, disponibilidade` | Piso de geração de uma RE de termo único com `FU` de coeficiente ±1 (sem termos `FT`/`FI`, salvo `FT` de térmica GNL, cuja geração comandada no `GL`, limitada à faixa do `TG`, vezes o coeficiente sai do limite): `limite_inferior` do `LU` por patamar, herdado entre estágios dentro de [`estagio_inicial`, `estagio_final`]. Um `FU` com `frequencia` (meia-usina de 50 ou 60 Hz de Itaipu) não entra aqui: vai para o grupo da frequência em `constraints/hydro_unit_group_bounds.parquet`. Acima do máximo declarado da usina, fica como no deck, com o aviso `hydro-bounds-floor-above-declared-capacity` (ou só com `decomp-bound-floor-above-ceiling`, se também estiver acima de um teto do estágio): o Novomodelo cobra o que falta como violação. |
| `max_generation_mw` | `dadger.rvN` › `RE` › `codigo_restricao`, `dadger.rvN` › `RE` › `estagio_inicial`, `dadger.rvN` › `RE` › `estagio_final`, `dadger.rvN` › `LU` › `limite_superior`, `dadger.rvN` › `FU` › `codigo_usina`, `dadger.rvN` › `FU` › `coeficiente`, `dadger.rvN` › `FT` › `coeficiente`, `dadgnl.rvN` › `GL` › `geracao`, `dadgnl.rvN` › `TG` › `inflexibilidade, disponibilidade`, `hidr.dat` › `potencia_nominal_conjunto_1..5`, `dadger.rvN` › `MP` › `manutencao`, `dadger.rvN` › `FD` › `fator` | Teto de geração de uma RE de termo único com `FU` de coeficiente ±1 (com o mesmo desconto da geração GNL comandada que o piso): `limite_superior` do `LU` por patamar. Um `FU` com `frequencia` limita o grupo dessa frequência em `constraints/hydro_unit_group_bounds.parquet`, não a usina. Para Itaipu (código 66), também a potência disponível da usina em todos os estágios: a soma, sobre os dois grupos, da potência do conjunto × `MP` × `FD` da sua frequência, a mesma Pdisp que o DECOMP reporta para a usina. Fica acima ou igual à soma dos tetos dos grupos em cada patamar e não limita além deles. Vale o menor dos tetos; acima do `generation.max_generation_mw` declarado da usina, é reduzido ao declarado (o Novomodelo rejeita um teto acima da capacidade), com o diagnóstico `hydro-bounds-clamped-to-declared-capacity` quando a diferença passa da precisão escrita do deck (1e-6 relativo ao declarado). BELO MONTE tem RE de 11000 MW sobre 10999,9984 MW de máquinas (18 de 611,111 MW, lidas em float32 do `hidr.dat`), 1,4e-7 abaixo, dentro dessa precisão: o teto é reduzido sem diagnóstico. |
| `min_storage_hm3` | `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `HV` › `codigo_restricao`, `dadger.rvN` › `HV` › `estagio_inicial`, `dadger.rvN` › `HV` › `estagio_final`, `dadger.rvN` › `LV` › `limite_inferior`, `dadger.rvN` › `CV` › `codigo_usina`, `dadger.rvN` › `CV` › `tipo`, `dadger.rvN` › `CV` › `coeficiente`, `dadger.rvN` › `AC` › `COTVOL` | Piso de armazenamento por estágio, sem patamar: o `volume_minimo` efetivo do estágio quando a faixa efetiva difere da faixa declarada em `system/hydros.json` (um `AC VOLMIN`/`VOLMAX` temporal, ou a faixa de uma usina reservatório cujo `AC` fixa o nível, estendida aos volumes dos estágios: ver `hydros[].reservoir.min_storage_hm3` de `system/hydros.json`), que num estágio com `AC VOLMIN` igual a `AC VOLMAX` é o volume do nível, igual ao teto, ou, numa usina a fio d'água operada cujo `AC` fixa o nível, no lugar desse piso e em todos os estágios, o `volume_referencia` do `hidr.dat`, igual ao teto (`max_storage_hm3`): uma trava que mantém o armazenamento fixo, como no DECOMP, dentro da faixa declarada para a usina; e/ou o `limite_inferior` do `LV` de uma RHV de termo único sobre `VARM`, que é relativo ao volume útil e é somado ao piso efetivo do estágio para virar hm³ absoluto. Abaixo do `reservoir.min_storage_hm3` declarado da usina, é elevado a ele, com a nota `hydro-bounds-storage-floor-below-minimum`: o volume não fica abaixo desse mínimo, então a elevação não restringe. O Novomodelo impõe o piso como limite do volume da usina, sem cobrar violação; acima do `reservoir.max_storage_hm3` declarado, ou do teto do estágio, além da precisão escrita do deck (1e-6 relativo), a conversão para com `source-field-parse`, nomeando os registros, e dentro dela o piso é reduzido ao limite sem diagnóstico. |
| `max_storage_hm3` | `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `volume_referencia`, `dadger.rvN` › `VE` › `codigo_usina`, `dadger.rvN` › `VE` › `volume`, `dadger.rvN` › `HV` › `codigo_restricao`, `dadger.rvN` › `LV` › `limite_superior`, `dadger.rvN` › `CV` › `codigo_usina`, `dadger.rvN` › `CV` › `tipo`, `dadger.rvN` › `CV` › `coeficiente`, `dadger.rvN` › `AC` › `COTVOL` | Teto de armazenamento por estágio: o `volume_maximo` efetivo do estágio quando a faixa efetiva difere da faixa declarada (ver `min_storage_hm3`) ou, numa usina a fio d'água operada cujo `AC` fixa o nível, no lugar desse teto e em todos os estágios, o `volume_referencia` do `hidr.dat`, igual ao piso (ver a trava em `min_storage_hm3`); o volume de espera `VE` (percentual do volume útil por estágio, `volume_k` → estágio k−1; um estágio em branco, ou além do registro, lê 0 %, pois o manual não dá padrão, e o teto fica no mínimo do envelope) convertido em hm³ absoluto e emitido só quando fica abaixo do envelope; e o `limite_superior` do `LV` de uma RHV de termo único sobre `VARM`, somado ao piso efetivo do estágio. O menor teto prevalece; acima do `reservoir.max_storage_hm3` declarado da usina, é reduzido ao declarado (a usina não armazena além do reservatório), com o diagnóstico `hydro-bounds-clamped-to-declared-capacity` quando a diferença passa da precisão escrita do deck (1e-6 relativo ao declarado). |
| `min_diversion_m3s` | `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `LQ` › `limite_inferior`, `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `CQ` › `tipo`, `dadger.rvN` › `CQ` › `coeficiente`, `hidr.dat` › `desvio`, `dadger.rvN` › `AC` › `DESVIO` | Piso de vazão desviada de uma RHQ de termo único sobre `QDES`: `limite_inferior` do `LQ` por patamar. Um `desvio` de base sem limite RHQ recebe piso 0.0 em todos os estágios junto com o teto de canal. Um piso positivo obriga o bloco `diversion` em `system/hydros.json`. Um `QDES` sobre usina sem desvio para a conversão (ver `constraints/generic_constraints.json`). |
| `max_diversion_m3s` | `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `LQ` › `limite_superior`, `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `CQ` › `tipo`, `dadger.rvN` › `CQ` › `coeficiente`, `hidr.dat` › `desvio`, `dadger.rvN` › `AC` › `DESVIO` | Teto de vazão desviada de uma RHQ de termo único sobre `QDES`: `limite_superior` do `LQ` por patamar. Para um `desvio` de base (`hidr.dat` ou `AC DESVIO`) sem limite RHQ, o teto é o `limite_vazao` do `AC DESVIO` ou, na falta dele, o `generation.max_turbined_m3s` da usina receptora, em todos os estágios, para que a água desviada não fique presa em [0, 0]. Fechado em 0 quando a usina receptora do desvio está fora do caso (diagnóstico `decomp-diversion-channel-dropped`). |
| `min_spillage_m3s` | `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `LQ` › `limite_inferior`, `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `CQ` › `tipo`, `dadger.rvN` › `CQ` › `coeficiente` | Piso de vertimento de uma RHQ de termo único sobre `QVER`: `limite_inferior` do `LQ` por patamar, herdado entre estágios. |
| `max_spillage_m3s` | `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `LQ` › `limite_superior`, `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `CQ` › `tipo`, `dadger.rvN` › `CQ` › `coeficiente`, `dadger.rvN` › `UH` › `limite_superior_vertimento` | Teto de vertimento de uma RHQ de termo único sobre `QVER` (`limite_superior` do `LQ` por patamar, herdado entre estágios). O teto estático do `UH` (campo 9, `limite_superior_vertimento`, em m³/s) entra neste arquivo só nas células (usina, estágio) em que uma RHQ de termo único sobre `QVER` também limita o vertimento, e é intersectado com ela: o menor teto prevalece. Nas demais células o teto do `UH` vive em `hydros.json`. |
| `water_withdrawal_m3s` | `dadger.rvN` › `TI` › `codigo_usina`, `dadger.rvN` › `TI` › `taxa` | Retirada consuntiva de irrigação (m³/s, positiva = água removida) do registro `TI`, `taxa_k` → estágio k−1, sempre de estágio (sem patamar); um estágio em branco, ou além do registro, lê 0 m³/s, pois o manual não dá padrão, e uma taxa nula não gera valor. Resolvida em tabela própria e anexada à linha da célula, pois não é um eixo de faixa (só piso). |
| `filling_min_rate_m3s` | `dadger.rvN` › `VM` › `codigo_usina`, `dadger.rvN` › `VM` › `taxa_enchimento`, `dadger.rvN` › `UH` › `estagio_inicio_producao` *(condicional: somente quando o deck tem usina que enche o volume morto: `volume_morto_inicial` (campo 8 do `UH`) abaixo do volume mínimo e ao menos uma taxa `VM` não nula antes de `estagio_inicio_producao`)* | Taxa de enchimento do volume morto (m³/s) do registro `VM`, um valor por estágio até a entrada da usina em operação (`estagio_inicio_producao` do `UH`), como escrito no `VM`: uma posição em branco ou ausente lê 0. Sempre de estágio (sem patamar) e só piso. Resolvida na mesma tabela da `water_withdrawal_m3s` e anexada à linha da célula. |

### `constraints/hydro_unit_group_bounds.parquet`

**Lê:** `dadger.rvN` (`UH`, `SB`, `CT`, `DP`, `DT`, `AC`, `MP`, `FD`, `RI`, `RE`, `LU`, `FU`), `hidr.dat`, `polinjus.csv` (opcional), `vazoes.rvN`  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/group_bounds.py`

Limites por (usina, grupo, estágio, patamar) dos `unit_groups` de `system/hydros.json`: a potência disponível do estágio (instalada × `MP` × `FD`) e o engolimento máximo do estágio de cada grupo em todos os estágios, limitando ou não, mais os pisos e tetos por frequência do `RI` de Itaipu e os limites das `RE` de termo único sobre uma frequência de Itaipu. Os valores são calculados em `converters/hydro/bounds.py`; este módulo só os dispõe em linhas. Um piso acima do teto do grupo fica como no deck, com o aviso `decomp-bound-floor-above-ceiling` (o DECOMP viola o que for mais barato e o Novomodelo cobra a violação), ou é reduzido ao teto sem diagnóstico dentro da precisão escrita do deck.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `hydro_id` | `dadger.rvN` › `UH` › `codigo_usina` *(derivado)* | Id Novomodelo da usina. |
| `hydro_unit_group_id` | `dadger.rvN` › `MP` › `frequencia`, `dadger.rvN` › `FD` › `frequencia` *(derivado)* | Id do grupo dentro da usina: 0 para o grupo único; 0 (50 Hz) e 1 (60 Hz) para Itaipu, na ordem crescente das frequências de `MP`/`FD`. O Novomodelo casa a linha pelo id declarado, não pela posição. |
| `stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | Índice 0-based do estágio no calendário operativo; as colunas `manutencao_k`/`fator_k` de `MP`/`FD` e o `estagio` do `RI` são resolvidos para esse índice. |
| `block_id` | `dadger.rvN` › `DP` › `numero_patamares` *(derivado)* | Nulo na linha-base; 0..n−1 quando um piso ou teto `RI` de Itaipu difere entre patamares do estágio (a linha-base recebe então a média ponderada pelas horas) ou quando uma `RE` por frequência limita o grupo, por patamar. Disponibilidade e engolimento são valores de estágio. |
| `min_turbined_m3s` | — *(sempre nulo)* | Sempre nulo: nenhum registro do DECOMP declara turbinamento mínimo por grupo. |
| `max_turbined_m3s` | `hidr.dat` › `numero_conjuntos_maquinas`, `hidr.dat` › `maquinas_conjunto_1..5`, `hidr.dat` › `vazao_nominal_conjunto_1..5`, `hidr.dat` › `potencia_nominal_conjunto_1..5`, `hidr.dat` › `queda_nominal_conjunto_1..5`, `hidr.dat` › `tipo_turbina`, `hidr.dat` › `a0_volume_cota..a4_volume_cota`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas`, `hidr.dat` › `tipo_perda`, `dadger.rvN` › `AC` › `NUMCON`, `dadger.rvN` › `AC` › `NUMMAQ`, `dadger.rvN` › `AC` › `VAZEFE`, `dadger.rvN` › `AC` › `POTEFE`, `dadger.rvN` › `AC` › `ALTEFE`, `dadger.rvN` › `AC` › `COTVOL`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `dadger.rvN` › `AC` › `PROESP`, `dadger.rvN` › `AC` › `JUSMED`, `dadger.rvN` › `AC` › `PERHID`, `hidr.dat` › `tipo_regulacao`, `hidr.dat` › `codigo_usina_jusante`, `hidr.dat` › `numero_polinomios_jusante`, `hidr.dat` › `referencia_jusante_k`, `hidr.dat` › `a0_jusante_k..a4_jusante_k`, `hidr.dat` › `posto`, `polinjus.csv` › `hidreletrica_curvajusante · nivel_montante_referencia`, `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · limite_superior_vazao_jusante`, `polinjus.csv` › `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0..coeficiente_a4`, `vazoes.rvN` › `previsoes · coluna do posto`, `vazoes.rvN` › `cenarios_gerados · coluna do posto`, `vazoes.rvN` › `probabilidades · probabilidade (estagio terminal)`, `dadger.rvN` › `UH` › `volume_inicial`, `dadger.rvN` › `DP` › `duracao_patamar`, `dadger.rvN` › `AC` › `NUMJUS`, `dadger.rvN` › `AC` › `NUMPOS`, `dadger.rvN` › `MP` › `manutencao`, `dadger.rvN` › `FD` › `fator` | Engolimento máximo do estágio (o cálculo de `generation.max_turbined_m3s` em `system/hydros.json`, avaliado no estágio em vez do máximo), emitido em todos os estágios. Para Itaipu, `min(T, Pdisp_g / ρ_eq)` por conjunto, como no envelope do grupo. |
| `min_generation_mw` | `dadger.rvN` › `RI` › `estagio`, `dadger.rvN` › `RI` › `geracao_minima_50_hz`, `dadger.rvN` › `RI` › `geracao_minima_60_hz`, `dadger.rvN` › `LU` › `limite_inferior`, `dadger.rvN` › `FU` › `frequencia` *(condicional: somente para Itaipu (código 66) operada com registro `RI` ou com `RE` por frequência)* | Piso de geração por frequência de Itaipu: `geracao_minima_50_hz` no grupo 0 e `geracao_minima_60_hz` no grupo 1, por patamar (colunas `_1`..`_5`), com estágios não declarados herdando o anterior (o `RI` precisa declarar o estágio 1). Uma `RE` de termo único cujo `FU` traz `frequencia` 50 ou 60 limita o grupo dessa frequência com o `limite_inferior` do `LU`; vale o maior dos pisos. `frequencia` em outra usina interrompe a conversão. |
| `max_generation_mw` | `hidr.dat` › `numero_conjuntos_maquinas`, `hidr.dat` › `maquinas_conjunto_1..5`, `hidr.dat` › `potencia_nominal_conjunto_1..5`, `dadger.rvN` › `AC` › `NUMCON`, `dadger.rvN` › `AC` › `NUMMAQ`, `dadger.rvN` › `AC` › `POTEFE`, `dadger.rvN` › `MP` › `codigo_usina`, `dadger.rvN` › `MP` › `manutencao`, `dadger.rvN` › `FD` › `codigo_usina`, `dadger.rvN` › `FD` › `fator`, `dadger.rvN` › `RI` › `geracao_maxima_50_hz`, `dadger.rvN` › `RI` › `geracao_maxima_60_hz` | Potência disponível do estágio: instalada efetiva do estágio × `manutencao_k` (`MP`) × `fator_k` (`FD`), fator 1.0 quando a usina não tem o registro ou o estágio está em branco ou além dele (padrão do manual), emitida em todos os estágios e limitada ao envelope do grupo. Para Itaipu o cálculo é por grupo, com a linha `MP`/`FD` da frequência correspondente (obrigatória); limitam também o grupo a geração máxima do `RI` (`geracao_maxima_50_hz` no grupo 0 e `geracao_maxima_60_hz` no grupo 1, por patamar, com a mesma herança de estágios do piso) e o `limite_superior` do `LU` de uma `RE` por frequência, truncado à potência declarada do grupo (com o diagnóstico `decomp-re-unit-group-generation-clamped` quando a diferença passa da precisão escrita do deck); vale o menor dos tetos. O teto hidráulico ρ_eq × engolimento não é duplicado aqui: age pelo `max_turbined_m3s`. |

### `constraints/thermal_bounds.parquet`

**Lê:** `dadger.rvN` (`CT`, `RE`, `LU`, `FU`, `FT`, `FI`, `SB`, `UH`, `DP`, `DT`), `dadgnl.rvN` (opcional) (`GL`, `TG`)  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/converters/thermal.py`

Limites de geração e CVU de cada térmica de `CT` em cada estágio (estágios não declarados herdam o último; estágio 1 obrigatório), intersectados com as restrições elétricas `RE` de termo único sobre uma térmica (`FT` com coeficiente ±1 e limites `LU`). Térmicas GNL não recebem linhas. Um piso acima do teto, que o Novomodelo imporia dos dois lados, para a conversão com `source-field-parse`, nomeando os registros.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `thermal_id` | `dadger.rvN` › `CT` › `codigo_usina` *(derivado)* | Id da térmica em `system/thermals.json`. |
| `stage_id` | `dadger.rvN` › `CT` › `estagio`, `dadger.rvN` › `RE` › `estagio_inicial, estagio_final` *(derivado)* | Índice 0-based do estágio; uma linha de custo para cada estágio do calendário. |
| `block_id` | `dadger.rvN` › `DP` › `numero_patamares`, `dadger.rvN` › `CT` › `cvu` *(derivado)* | Todo estágio tem uma linha de `block_id` nulo, que leva o CVU ponderado pelas horas de patamar. Há também uma linha por patamar (`0..n-1`) quando ocorre ao menos um destes casos: `disponibilidade` ou `inflexibilidade` variam entre patamares; uma `RE` por patamar atinge a térmica; os `cvu_k` do estágio não são todos iguais. A linha de patamar traz as colunas que tem (limites exatos do patamar, `cvu_k` do patamar, ou ambos) e o Novomodelo resolve coluna a coluna: patamar, depois estágio, depois registro. |
| `min_generation_mw` | `dadger.rvN` › `CT` › `inflexibilidade`, `dadger.rvN` › `DP` › `duracao`, `dadger.rvN` › `LU` › `limite_inferior`, `dadger.rvN` › `FT` › `coeficiente`, `dadgnl.rvN` › `GL` › `geracao`, `dadgnl.rvN` › `TG` › `inflexibilidade, disponibilidade` | Inflexibilidade por patamar de `CT` (ponderada por horas na linha de base, exata por patamar); quando uma `RE` de termo único `FT` limita a térmica, o maior entre os limites inferiores (coeficiente −1 troca e inverte os lados); um outro termo `FT` da `RE` sobre térmica GNL do `dadgnl` não conta como termo, e a sua geração comandada no `GL`, limitada à faixa do `TG`, vezes o coeficiente sai dos limites. Nulo nas linhas que só carregam custo: a linha de estágio quando os limites são por patamar e as linhas de patamar quando só o CVU varia. |
| `max_generation_mw` | `dadger.rvN` › `CT` › `disponibilidade`, `dadger.rvN` › `DP` › `duracao`, `dadger.rvN` › `LU` › `limite_superior`, `dadger.rvN` › `FT` › `coeficiente`, `dadgnl.rvN` › `GL` › `geracao`, `dadgnl.rvN` › `TG` › `inflexibilidade, disponibilidade` | Disponibilidade por patamar de `CT` (ponderada por horas na linha de base, exata por patamar); com `RE`/`FT`, o menor entre os limites superiores, com o mesmo desconto da geração GNL comandada. Nulo nas linhas que só carregam custo: a linha de estágio quando os limites são por patamar e as linhas de patamar quando só o CVU varia. |
| `cost_per_mwh` | `dadger.rvN` › `CT` › `cvu`, `dadger.rvN` › `DP` › `duracao` | Linha de estágio (`block_id` nulo): CVU do estágio ponderado pelas horas de patamar (`cvu_k`, em branco lido como 0). Quando os `cvu_k` do estágio não são todos iguais, cada linha de patamar traz o `cvu_k` exato do patamar, que prevalece sobre a média; senão as linhas de patamar têm custo nulo e vale o da linha de estágio. |

### `constraints/line_bounds.parquet`

**Lê:** `dadger.rvN` (`IA`, `RI`, `SB`, `UH`, `CT`, `DP`, `DT`), `hidr.dat`  
**Quando:** sempre.  
**Código:** `src/novomodelo_bridge/decomp/converters/network.py`

Limites de intercâmbio por linha e estágio a partir de `IA` (estágios não declarados herdam o último declarado; estágio 1 obrigatório). Por (linha, estágio) há uma única linha de base quando os patamares são uniformes, ou uma linha por patamar quando não são, nunca ambas.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `line_id` | `dadger.rvN` › `IA` › `nome_submercado_de, nome_submercado_para` *(derivado)* | Id da linha em `system/lines.json`. |
| `stage_id` | `dadger.rvN` › `IA` › `estagio` *(derivado)* | Índice 0-based do estágio; uma linha para cada estágio do calendário, com herança dos estágios `IA` não declarados. |
| `block_id` | `dadger.rvN` › `DP` › `numero_patamares` *(derivado)* | Nulo na linha de base (todos os patamares); `0..n-1` quando os limites de `IA` variam entre patamares naquele estágio, caso em que cada patamar recebe a sua própria linha e a base é descartada. |
| `direct_mw` | `dadger.rvN` › `IA` › `limite_de_para`, `dadger.rvN` › `RI` › `geracao_maxima_60_hz` | Linha de base: o maior `limite_de_para_k` do estágio; linhas por patamar: o `limite_de_para_k` do próprio patamar, em MW absolutos. O sentinela 99999 passa como capacidade grande. A linha `IV-SE` criada pela conversão recebe o maior `geracao_maxima_60_hz` de `RI` em todos os estágios (99999 sem `RI`). |
| `reverse_mw` | `dadger.rvN` › `IA` › `limite_para_de`, `dadger.rvN` › `RI` › `geracao_maxima_60_hz` | Mesma regra de `direct_mw` com `limite_para_de_k`; a linha `IV-SE` criada usa o mesmo valor do sentido direto. |

### `constraints/pumping_bounds.parquet`

**Lê:** `dadger.rvN` (`HQ`, `LQ`, `CQ`, `UE`, `SB`, `UH`, `CT`, `DP`, `DT`)  
**Quando:** somente quando alguma restrição hidráulica `HQ` de termo único `QBOM` (coeficiente ±1 em `CQ`) limita uma estação de bombeamento declarada em `UE`  
**Código:** `src/novomodelo_bridge/decomp/converters/single_term_bounds.py`

Limites de vazão bombeada por estação, estágio e patamar, oriundos exclusivamente das restrições `HQ`/`LQ`/`CQ` cujo único termo é `QBOM`. Os limites de `UE` ficam em `system/pumping_stations.json`. Um `QBOM` sem estação correspondente é avisado e ignorado. Um piso acima do teto, que o Novomodelo imporia dos dois lados, para a conversão com `source-field-parse`, nomeando os registros.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `pumping_station_id` | `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `UE` › `codigo_usina` *(derivado)* | Id da estação em `system/pumping_stations.json`, resolvido pelo `codigo_usina` do termo `QBOM`. |
| `stage_id` | `dadger.rvN` › `HQ` › `estagio_inicial, estagio_final`, `dadger.rvN` › `LQ` › `estagio` *(derivado)* | Índice 0-based de cada estágio entre `estagio_inicial` e `estagio_final` da `HQ`; estágios sem `LQ` herdam o limite declarado mais recente (os anteriores à primeira declaração herdam a primeira). |
| `block_id` | `dadger.rvN` › `DP` › `numero_patamares` *(derivado)* | Sempre `0..n-1`: os limites `LQ` são por patamar, logo cada estágio se materializa em uma linha por patamar do calendário. |
| `min_m3s` | `dadger.rvN` › `LQ` › `limite_inferior`, `dadger.rvN` › `CQ` › `coeficiente` | `limite_inferior_k` da `LQ` (coeficiente −1 troca e inverte os lados); nulo quando em branco ou no sentinela ilimitado. Com mais de uma restrição sobre a mesma estação, o maior dos limites inferiores. |
| `max_m3s` | `dadger.rvN` › `LQ` › `limite_superior`, `dadger.rvN` › `CQ` › `coeficiente` | `limite_superior_k` da `LQ`; nulo quando em branco ou no sentinela ilimitado. Com mais de uma restrição sobre a mesma estação, o menor dos limites superiores. |

### `constraints/contract_bounds.parquet`

**Lê:** `dadger.rvN` (`CI`, `CE`, `SB`, `UH`, `CT`, `DP`, `DT`)  
**Quando:** somente quando `dadger` declara ao menos um contrato `CI`/`CE` real (tabela não vazia)  
**Código:** `src/novomodelo_bridge/decomp/converters/contracts.py`

Limites e preço de cada contrato por estágio (estágios não declarados herdam o último; estágio 1 obrigatório). Por (contrato, estágio) há uma única linha de base quando `limite_inferior`, `limite_superior` e `custo` são uniformes entre patamares, ou uma linha por patamar quando não são, nunca ambas. Um piso acima do teto, que o Novomodelo imporia dos dois lados, para a conversão com `source-field-parse`, nomeando os registros.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `contract_id` | `dadger.rvN` › `CI` › `numero_contrato`, `dadger.rvN` › `CE` › `numero_contrato` *(derivado)* | Id do contrato em `system/energy_contracts.json`. |
| `stage_id` | `dadger.rvN` › `CI` › `estagio`, `dadger.rvN` › `CE` › `estagio` *(derivado)* | Índice 0-based do estágio; uma entrada para cada estágio do calendário. |
| `block_id` | `dadger.rvN` › `DP` › `numero_patamares` *(derivado)* | Nulo na linha de base (todos os patamares); `0..n-1` quando algum dos três valores varia entre patamares naquele estágio, caso em que cada patamar recebe a sua própria linha e a base é descartada. |
| `min_mw` | `dadger.rvN` › `CI` › `limite_inferior`, `dadger.rvN` › `CE` › `limite_inferior`, `dadger.rvN` › `DP` › `duracao` | Linha de base: `limite_inferior_k` ponderado pelas horas de patamar; linhas por patamar: o valor exato do patamar. |
| `max_mw` | `dadger.rvN` › `CI` › `limite_superior`, `dadger.rvN` › `CE` › `limite_superior`, `dadger.rvN` › `DP` › `duracao` | Linha de base: `limite_superior_k` ponderado pelas horas de patamar; linhas por patamar: o valor exato do patamar. |
| `price_per_mwh` | `dadger.rvN` › `CI` › `custo`, `dadger.rvN` › `CE` › `custo`, `dadger.rvN` › `DP` › `duracao` | Linha de base: `custo_k` ponderado pelas horas de patamar; linhas por patamar: o custo exato do patamar. Negativo nas exportações, positivo nas importações. |

### `constraints/penalty_overrides_bus_deficit.parquet`

**Lê:** `dadger.rvN` (`CD`, `DP`)  
**Quando:** somente quando algum submercado declara duas ou mais curvas `CD`  
**Código:** `src/novomodelo_bridge/decomp/converters/network.py`

Sobrescreve, por estágio e patamar de carga, a profundidade de cada segmento de déficit de `system/buses.json`, mantidos os custos.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `bus_id` | `dadger.rvN` › `CD` › `codigo_submercado`, `dadger.rvN` › `CD` › `codigo_curva` *(derivado)* | Id Novomodelo de cada submercado com duas ou mais curvas `CD`, em ordem crescente de id. Um submercado de uma só curva, os fictícios e a barra `IV` não têm linhas e seguem a curva de `system/buses.json`. |
| `stage_id` | `dadger.rvN` › `DP` › `estagio` *(derivado)* | `estagio - 1` de todo estágio do calendário, por barra, patamar de carga e segmento; nenhum estágio de pós-estudo. |
| `block_id` | `dadger.rvN` › `DP` › `numero_patamares` *(derivado)* | Índice 0-based de cada patamar de carga do estágio, por barra, estágio e segmento. |
| `segment_index` | `dadger.rvN` › `CD` › `codigo_curva` *(derivado)* | Posição 0-based do segmento em `deficit_segments` da barra em `system/buses.json`: um por curva `CD` do submercado, em ordem crescente de `codigo_curva`. |
| `depth_mw` | `dadger.rvN` › `CD` › `limite_superior`, `dadger.rvN` › `DP` › `carga` | Profundidade em MW: o `limite_superior` da curva, em % da carga, no registro `CD` em vigor no estágio (o último declarado até ele), vezes a carga `DP` do submercado no estágio e patamar, sem a carga da ANDE que o `RI` declara para Itaipu; nula no último segmento de cada barra (ilimitado). |

### `constraints/generic_constraints.json`

**Lê:** `lib_restricao-eletrica-especial*.csv` (opcional), `dadger.rvN` (`SB`, `CT`, `UH`, `MP`, `FD`, `PQ`, `DP`, `DT`, `RE`, `LU`, `FU`, `FT`, `FI`, `FE`, `CI`, `CE`, `HQ`, `LQ`, `CQ`, `HV`, `LV`, `CV`, `HE`, `EZ`, `CM`, `CD`, `IA`, `UE`, `RI`, `AC`), `dadgnl.rvN` (opcional) (`TG`), `renovaveis*` (opcional), `hidr.dat`  
**Quando:** somente quando ao menos uma restrição especial (RE com vários termos ou com termo `FE`, RHQ/RHV ou RHE) não se reduz a um limite de entidade e sobrevive como restrição genérica, quando Itaipu é operada e o `RI` declara `carga_ande` positiva, ou quando alguma restrição do arquivo LIBs de restrições elétricas vale em algum estágio e patamar  
**Esquema:** [generic_constraints.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/generic_constraints.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/constraints.py`

Uma entrada por restrição especial que não se reduz a limite de entidade: `RE` com vários termos (`FU`/`FT`/`FI`/`FE`) ou com termo de contrato (`FE`), `RHQ`/`RHV` com vários termos ou coeficiente não unitário, `RHQ` de termo único cujos limites não têm valor comum com os de outra `RHQ` sobre a mesma variável da mesma usina (cada uma com a sua folga, ao mesmo custo, como no modelo de origem, que viola a mais barata), `RHE` (energia armazenada por REE), emitidas nessa ordem sobre um único espaço de ids. Por último vem `RI_ANDE`, quando Itaipu é operada e o `RI` declara `carga_ande` positiva: a geração de Itaipu na barra do seu submercado, onde fica o grupo de 50 Hz, maior ou igual à carga da ANDE em cada estágio e patamar, pois o DECOMP desconta essa carga da geração de 50 Hz entregue ao submercado, e só esse grupo a atende. Um termo nulo também no DECOMP sai da soma e o resto da restrição é mantido, com nota: `FU` de uma `RE` sobre usina cujo `UH` não traz volume inicial, que o DECOMP não opera (uma `RE` que fica com um só termo vira limite de entidade), e `FI` de uma `RE` sobre par que nenhum `IA` liga; uma restrição sem termo restante é pulada inteira, com aviso. Um termo `FT` de uma `RE` sobre térmica GNL do `dadgnl` sai da soma, e o seu coeficiente vezes a geração comandada no `GL` em cada estágio e patamar é descontado dos limites, como faz o DECOMP; uma `RE` que fica sem termo é pulada, com nota, e um estágio em que o termo vale sem semana `GL` interrompe a conversão, como interrompe o DECOMP. Uma restrição com termo não resolvível (`FU` de usina sem `UH`, `FU` por frequência, `FT` de térmica sem `CT` nem `TG`, `FI` com submercado sem `SB`, `FE` sem contrato `CI`/`CE` com o seu número no seu submercado, `QBOM`/`VBOM` sem estação `UE`, REE sem reservatório de regularização mensal) é pulada inteira, com diagnóstico. Uma restrição `RE`/`HQ`/`HV` sem nenhum coeficiente no seu primeiro estágio interrompe a conversão, como no modelo de origem. Em `HQ` e `HV`, um termo com coeficiente zero em todos os estágios da restrição sai dela, com nota, antes de a conversão decidir entre limite de entidade e restrição genérica; uma restrição que fica sem termo é deixada de fora e, se os seus limites excluem zero em algum estágio, a conversão para com `source-field-parse`. Um registro `CQ`/`CV` sem `tipo` e um termo `QDES`/`VDES` sobre usina sem desvio (sem `desvio` no `hidr.dat` e sem `AC DESVIO`) também param a conversão com `source-field-parse`, nomeando as restrições. Depois de todas essas vêm as restrições do arquivo LIBs de restrições elétricas, em ordem de id, e as expressões nomeadas que elas leem, em `expressions`. Cada restrição do arquivo é dividida em trechos de uma só relação e um só tratamento de violação, e cada trecho é uma restrição genérica que vale só nas suas células (estágio e patamar), contíguas ou não; uma restrição que não vale em nenhuma célula fica de fora, e as que não saem como uma só restrição com o seu código são listadas no diagnóstico informativo `decomp-electrical-restrictions-split`. Cada texto (fórmula, lado de inequação, condição de regra) é analisado e reescrito com espaçamento canônico, sem avaliar, dobrar ou selecionar nada: `ger_usih` → `hydro_generation`, `ger_usit` → `thermal_generation`, `ger_pee` → `non_controllable_generation`, `disp_usih` → `hydro_availability`, `val_demanda` → `bus_load_value`, `ener_comerc` → `contract_import` ou `contract_export` (pelo tipo declarado do contrato), `ener_interc(de, para)` → `line_flow(source_bus=…, target_bus=…)`, `ger_conjh(usina, conjunto)` → `hydro_generation(…, bus=…)` e `se` → `if`; numa condição, `&` e `|` saem como `and` e `or`, os únicos conectivos que o Novomodelo lê. Um número escrito junto da chamada ou do parêntese que multiplica, como em `0.5ger_usih(66)` ou `2 (a + b)`, sai com um `*`; ele deve abrir o seu produto, e um depois de `*` ou `/`, ou junto de um nome sem parênteses, interrompe a conversão. Cada código de entidade vira o id que a conversão deu à entidade: usina operada → id de `system/hydros.json`; térmica de `CT` ou GNL de `dadgnl` → id de `system/thermals.json`; `codigo_pee` → id de `system/non_controllable_sources.json` (a numeração dos parques continua a das séries `PQ`); `codigo_submercado` → id de `system/buses.json`, mais o código 6 → barra de transbordo (IV); `numero_contrato` → id de `system/energy_contracts.json`; o conjunto de máquinas `n` → a barra do `n`-ésimo grupo, em ordem crescente de id, de `hydros[].unit_groups`, pois o Novomodelo lê a geração de uma usina por barra (Itaipu, código 66: conjunto 1 → a barra do submercado, onde fica o grupo de 50 Hz; 2 → a barra de transbordo (IV), onde fica o grupo de 60 Hz). Nenhum termo recebe argumento de patamar: uma chamada com mais ou menos argumentos do que o seu termo recebe, como uma com argumento de patamar, interrompe a conversão, com a restrição, a expressão ou a regra na mensagem. A carga do sistema, `val_demanda_sin` com ou sem parênteses, não tem termo no Novomodelo e é escrita no lugar como a soma de uma chamada `bus_load_value` por barra a que leva um `codigo_submercado`, uma vez cada, em ordem crescente de id, entre parênteses; com uma só barra, a chamada sozinha. `demanda` e `demanda_sin` são a carga como termo do LP no DECOMP, e o Novomodelo só lê a carga como dado: `demanda` vira `bus_load_value` e `demanda_sin` a mesma soma. Dentro de uma condição (o texto de uma regra de ativação e o primeiro argumento de `se`, com tudo o que está dentro dele) o DECOMP também só lê o valor da carga; fora dela, o DECOMP soma o multiplicador da restrição ao custo marginal de cada submercado cuja carga o termo lê, e o caso não, e o aviso `decomp-electrical-demand-in-cmo` lista cada restrição convertida cuja relação escreve um desses termos fora de condição, diretamente ou pelas expressões que ela cita fora de condição; `val_demanda` ou `val_demanda_sin` lê a mesma carga sem somar o multiplicador. Quando Itaipu é operada e o `RI` declara `carga_ande`, a carga da barra do submercado de Itaipu inclui a ANDE, que no DECOMP fica fora da carga do submercado e da do sistema; por isso todo termo de carga que lê essa barra (`val_demanda` e `demanda` com um código dessa barra, e todo `val_demanda_sin` e `demanda_sin`) é escrito como ele mesmo menos `@carga_ande`, entre parênteses, em restrição, expressão e regra de ativação. Se o arquivo declara um apelido ou uma expressão de nome `carga_ande`, que tomaria o lugar da carga da ANDE, um texto com um desses termos interrompe a conversão: o caso ainda não é convertido. Uma expressão, um apelido ou um termo de dado (`carga_ande`, `peq_*`) citado vira `@nome`, e `re(R)` vira `@restriction_<R>_formula`; os apelidos, os termos de dado e as expressões só de dados vão para `constraints/generic_parameters.json`. Um nome do deck que não é identificador do novomodelo, ou que colide com um parâmetro de outra conversão ou com um nome gerado, tem os caracteres inválidos trocados por `_` e recebe o menor sufixo `_<n>` livre a partir de 2, com o aviso `decomp-electrical-name-sanitized`. Nome ou função desconhecidos, `re(R)` de restrição sem fórmula própria, ciclo entre expressões, dois overrides de mesma precedência na mesma célula e um `se` cujos ramos escrevem termos do LP diferentes ou lhes dão coeficientes diferentes, ou que multiplica ou divide um termo do LP, interrompem a conversão, com a restrição, a expressão ou a regra na mensagem. O manual do DECOMP define a fórmula como expressão linear: um produto de dois termos do LP, uma divisão por uma expressão que lê um termo do LP, uma divisão por zero e um número ou uma operação entre dois números cujo valor não é finito, numa relação, numa condição ou numa expressão ou fórmula `re(R)` que elas leem, interrompem a conversão como texto malformado, com o passo recusado na mensagem; como na comparação dos ramos, só a operação entre dois números é dobrada, e uma divisão por apelido, termo de dado ou expressão só de dados é convertida, qualquer que seja o seu valor. Uma condição só lê dados de entrada, como manda o manual do DECOMP: cargas, apelidos, termos de dado e expressões e fórmulas `re(R)` sem termo do LP. Uma condição que lê um termo do LP, direta ou indiretamente por expressão ou fórmula `re(R)`, interrompe a conversão como texto malformado; `disp_usih` lido numa condição (diretamente, por expressão ou fórmula `re(R)`, ou pelos ramos de um `se`), `disp_usih` que multiplica ou divide um termo do LP e um `se` numa regra de ativação, também numa expressão que a regra lê, interrompem a conversão como texto que o Novomodelo não aceita. A mensagem traz a restrição, a expressão ou a regra, o texto e o termo, depois da referência pela qual ele é lido, quando há uma. Um termo sobre usina que o DECOMP não opera (cujo `UH` não traz volume inicial, ou marcada `NW`) e um `ener_interc` entre submercados que nenhuma linha de intercâmbio liga são nulos também no DECOMP: saem como `0`, o resto do texto é mantido e as notas `decomp-electrical-term-coupling-only-plant` e `decomp-electrical-term-interchange-no-line` listam esses termos. Um `ener_interc` entre submercados que mais de uma linha de intercâmbio liga, como quando o `IA` declara o par nos dois sentidos, interrompe a conversão: o termo ainda não é convertido, pois o Novomodelo recusa um `line_flow` que nomeia as duas barras sobre um par assim. Um termo sobre código sem entidade no caso convertido, ou sobre conjunto de máquinas que a usina não tem, deixa a sua restrição de fora, sem comparar os ramos dos seus `se` nem verificar as suas condições, e o mesmo vale para uma restrição que esses zeros deixam sem termo do LP em todas as suas relações; o aviso `decomp-electrical-bucket-a-unresolved` lista cada uma com os termos que a deixam de fora. Um termo `ger_conjh` sobre conjunto de máquinas cuja barra outro conjunto da mesma usina divide também deixa a restrição de fora, pois o Novomodelo lê a geração de uma usina por barra e não separa os dois conjuntos; o aviso `decomp-electrical-machine-set-shares-bus` lista cada uma com o termo. Um termo conta para cada restrição cujas relações ou regra de ativação o citam, direta ou indiretamente por expressões e fórmulas `re(R)`. Os ramos são comparados como o Novomodelo os compara: com as expressões e as fórmulas `re(R)` que citam incorporadas, só a operação entre dois números dobrada e nada reordenado; um apelido, um termo de dado e uma expressão só de dados são um valor cada. Só saem as expressões e os parâmetros que alguma restrição emitida alcança; os que nenhuma restrição do arquivo alcança são listados no diagnóstico informativo `decomp-electrical-unread-omitted`.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `constraints[].id` | `dadger.rvN` › `RE` › `codigo_restricao`, `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `HV` › `codigo_restricao`, `dadger.rvN` › `HE` › `codigo_restricao`, `dadger.rvN` › `RI` › `carga_ande`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · codigo_restricao` *(derivado)* | Id 0-based sequencial, atribuído na ordem de emissão `RE` → `HQ`/`HV` → `HE` → `RI_ANDE` (na ordem das linhas de declaração), apenas às restrições que sobrevivem. O código original fica em `name`. Restrição do arquivo LIBs que sai num só trecho: o `codigo_restricao`, sem renumeração, salvo quando ele já é id de uma restrição acima. Cada trecho de uma restrição dividida, e o trecho único cujo código colide, recebe um id novo, acima de todos os ids do caso (os das restrições acima e todos os códigos do arquivo), em ordem de código e de trecho; o código de uma restrição dividida não é id de nenhum trecho. |
| `constraints[].name` | `dadger.rvN` › `RE` › `codigo_restricao`, `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `HV` › `codigo_restricao`, `dadger.rvN` › `HE` › `codigo_restricao`, `dadger.rvN` › `RI` › `carga_ande`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · codigo_restricao` *(derivado)* | `RE_<codigo>`, `HQ_<codigo>`, `HV_<codigo>` ou `RHE_<codigo>`, conforme a família de origem, e `RI_ANDE` para a carga da ANDE. Restrição do arquivo LIBs: `constraint_<codigo_restricao>` quando sai num só trecho, e `constraint_<codigo_restricao>_<k>` no `k`-ésimo trecho de uma restrição dividida, a partir de 1, na ordem da primeira célula de cada trecho. |
| `constraints[].description` | `dadger.rvN` › `RE` › `codigo_restricao`, `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `HV` › `codigo_restricao`, `dadger.rvN` › `HE` › `codigo_restricao`, `dadger.rvN` › `RI` › `carga_ande` *(derivado)* | Texto fixo por família com o código de origem: `RE generic constraint N`, `RHQ generic constraint N`, `RHV generic constraint N`, `RHE stored-energy constraint N, stage S`; em `RI_ANDE`, `Itaipu 50 Hz generation serving the RI ANDE load`. As restrições do arquivo LIBs não têm `description`: o arquivo não as descreve. |
| `constraints[].expression` | `dadger.rvN` › `FU` › `codigo_usina`, `dadger.rvN` › `FU` › `coeficiente`, `dadger.rvN` › `FT` › `codigo_usina`, `dadger.rvN` › `FT` › `coeficiente`, `dadger.rvN` › `FI` › `codigo_submercado_de`, `dadger.rvN` › `FI` › `codigo_submercado_para`, `dadger.rvN` › `FI` › `coeficiente`, `dadger.rvN` › `FE` › `numero_contrato`, `dadger.rvN` › `FE` › `codigo_submercado`, `dadger.rvN` › `FE` › `coeficiente`, `dadger.rvN` › `CI` › `numero_contrato`, `dadger.rvN` › `CE` › `numero_contrato`, `dadger.rvN` › `CQ` › `codigo_usina`, `dadger.rvN` › `CQ` › `tipo`, `dadger.rvN` › `CQ` › `coeficiente`, `dadger.rvN` › `CV` › `codigo_usina`, `dadger.rvN` › `CV` › `tipo`, `dadger.rvN` › `CV` › `coeficiente`, `dadger.rvN` › `FU` › `estagio`, `dadger.rvN` › `FT` › `estagio`, `dadger.rvN` › `FI` › `estagio`, `dadger.rvN` › `FE` › `estagio`, `dadger.rvN` › `CQ` › `estagio`, `dadger.rvN` › `CV` › `estagio`, `dadger.rvN` › `CM` › `codigo_ree`, `dadger.rvN` › `CM` › `coeficiente`, `dadger.rvN` › `UH` › `codigo_ree`, `hidr.dat` › `codigo_usina_jusante`, `dadger.rvN` › `AC` › `NUMJUS`, `dadger.rvN` › `AC` › `JUSENA`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `dadger.rvN` › `EZ` › `codigo_usina`, `dadger.rvN` › `EZ` › `volume`, `dadger.rvN` › `IA` › `nome_submercado_de`, `dadger.rvN` › `IA` › `nome_submercado_para`, `dadger.rvN` › `UE` › `codigo_usina`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA · formula`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO · formula`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO · operador`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO · formula_limite`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · formula`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · operador`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · formula_limite`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · formula`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · formula` | Soma linear de termos `coeficiente * token`, com coeficiente unitário omitido: `FU` → `hydro_generation(id)` (um `FU` com `frequencia` numa restrição de vários termos descarta a restrição com `decomp-re-frequency-split-deferred`), `FT` → `thermal_generation(id)`, `FI` → `line_direct(id)`/`line_reverse(id)` pela orientação do par nas linhas `IA`, `FE` → `contract_import(id)`/`contract_export(id)` do contrato `CI`/`CE` com o `numero_contrato` do termo no seu submercado (o id de `system/energy_contracts.json`), `CQ.tipo` `QDEF`/`QTUR`/`QVER`/`QDES` → `hydro_outflow`/`hydro_turbined`/`hydro_spillage`/`hydro_diversion(id)`, `QBOM` → `pumping_flow(id)` da estação `UE`, `CV.tipo` `VARM` → `hydro_storage(id)`, `VDEF`/`VDES` → `hydro_outflow_volume`/`hydro_diversion_volume(id)` e `VBOM` → `pumping_volume(id)` da estação `UE` (volumes do estágio em hm³: a vazão de cada patamar vezes a sua duração, somada). Cada linha `FU`/`FT`/`FI`/`FE`/`CQ`/`CV` vale do seu `estagio` em diante: um coeficiente que muda entre os estágios da restrição, ou um termo declarado depois do primeiro estágio (ausente antes dele), vira `@coef_<família><código>_t<k> * token`, com os valores por estágio em `constraints/generic_parameters.json`; `HE` expande cada REE (`CM`), com o sinal do `CM`, na energia armazenada útil em MWh (a base do `%EAMAX`) dos reservatórios (`M` ou `S`) com volume útil positivo ligados ao REE por `UH.codigo_ree`, cada um valorado pela produtibilidade da sua cadeia energética, como o modelo de origem calcula: a cadeia segue o `AC JUSENA` onde declarado e, nas demais usinas, a jusante operada; uma usina fora da configuração nomeada pelo `AC JUSENA` (como COMP PAF-MOX) entra com a sua própria produtibilidade. Quando a cadeia é a rota hídrica do `hydros.json`, o termo é `@rho_acum_mwh_h<id> * hydro_useful_volume_final(<id>)`; senão, `@rho_chain_mwh_h<id> * hydro_useful_volume_final(<id>)`. Um reservatório cujo `AC` fixa um nível que muda entre os estágios usa `@rho_free_mwh_h<id>` no seu REE, também quando a cadeia é a rota hídrica, e `@rho_free_ez_mwh_h<id>` no REE abaixo do corte, ambos nulos nos estágios em que o `AC` fixa o nível. Acoplamento entre REEs: um reservatório com registro `EZ` próprio tem a cadeia cortada onde a jusante operada está em outro REE (como TRES MARIAS → SOBRADINHO); o REE da usina conta só o trecho até o corte, e o REE da primeira usina abaixo do corte recebe o volume do reservatório valorado pela cadeia dessa usina, com energia máxima de `EZ`% do volume útil (`@earm_max_ez_mwh_h<id>`). Sem `EZ` próprio, a cadeia inteira conta no REE do reservatório. O limite `min(V, EZ · Vu)` da parcela de jusante não é representável: o termo conta o volume inteiro, e o aviso `decomp-rhe-ez-cap-unmodeled` nomeia os estágios em que isso pode afrouxar o piso (ver `scalar_parameters[].expression` em `constraints/generic_parameters.json`). Com `tipo_limite` = 2 acrescenta `>= @pct_rhe<código> * (Σ ±@energia_máxima)`, com a fração por estágio do `HE` e a energia útil máxima de cada parcela. `RI_ANDE` → `hydro_generation(id, bus=…)` de Itaipu na barra do seu submercado, onde fica o grupo de 50 Hz. Restrição do arquivo LIBs: a relação que governa as células do trecho, traduzida como descrito acima. Na inequação, `formula operador formula_limite`, com operador `<=`, `>=` ou `==` (outro interrompe a conversão); na forma `FORMULA`, a fórmula, sem operador, com os limites em `generic_constraint_bounds.parquet`. Numa célula coberta por uma linha `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR`, `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR` ou `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR`, vale a relação da linha, a do patamar antes da de todos os patamares; o texto é comparado como o deck o escreve, então duas grafias da mesma relação são dois trechos. |
| `constraints[].active_when` | `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-HABILITA · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-HABILITA · codigo_regra_ativacao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-REGRA-ATIVACAO · codigo_regra_ativacao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-REGRA-ATIVACAO · regra_ativacao` *(derivado; condicional: somente nas restrições do arquivo LIBs que uma regra de ativação habilita (`RESTRICAO-ELETRICA-HABILITA`))* | A condição `regra_ativacao` da regra que habilita a restrição, traduzida como as fórmulas, com `&` e `\|` escritos `and` e `or`, em todos os trechos da restrição; quem a avalia é o novomodelo. Uma regra que o arquivo não declara interrompe a conversão, e também uma que lê um termo do LP, que lê `disp_usih`, que contém um `se`, diretamente ou numa expressão que lê, ou que divide por zero ou tem um valor que não é finito. |
| `constraints[].slack.enabled` | `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO · tipo_violacao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · tipo_violacao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · estagio_inicio`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · estagio_fim` *(derivado)* | `true` nas restrições dos registros e na `RI_ANDE`: são flexíveis, penalizadas em vez de infactíveis. Restrição do arquivo LIBs: `false` no trecho de tratamento `hard`, que não admite violação, e `true` no de tratamento `soft`. O tratamento de um estágio é o da linha `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO` que o cobre, senão o da linha `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO`, senão `soft` sem custo; mais de uma linha de horizonte inteiro, ou um estágio coberto por mais de uma linha por período, interrompe a conversão. |
| `constraints[].slack.penalty` | `dadger.rvN` › `CD` › `custo`, `dadger.rvN` › `HE` › `valor_penalidade`, `dadger.rvN` › `HE` › `tipo_penalidade`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO · custo_violacao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · custo_violacao`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `a0_volume_cota … a4_volume_cota`, `hidr.dat` › `canal_fuga_medio`, `hidr.dat` › `perdas, tipo_perda`, `dadger.rvN` › `UH` › `volume_inicial` *(condicional: somente quando a folga está ligada (`slack.enabled` = `true`))* | `RE`/`RI_ANDE`: H, com H = 850 × o maior custo de déficit do `CD` entre os submercados + 50 R$/MWh. `HQ`: H × ρ_max por hora, e `HV`: H × ρ_max × (1e6/3600) por hm³ (volume do estágio), com ρ_max a maior produtibilidade equivalente entre as usinas operadas. `RHE`, cobrada por MWh de violação: `valor_penalidade` do `HE` (R$/MWh) quando positivo, qualquer que seja o `tipo_penalidade` (campo 9), como no LP do DECOMP, que com 0 ou em branco apenas reporta a violação como inviabilidade; H, com aviso, quando ausente ou não positivo. Um `tipo_penalidade` diferente de 0, 1 ou branco, ou que muda entre os estágios de uma restrição, interrompe a conversão. Restrição do arquivo LIBs com tratamento `soft`: o `custo_violacao` do tratamento, que precisa ser finito e maior que 0; sem custo, H. O custo de um tratamento `hard` não é usado e as linhas que o dão são listadas no diagnóstico informativo `decomp-electrical-hard-treatment-cost-ignored`. |
| `constraints[].slack.penalty_basis` | — *(derivado; condicional: somente quando a folga está ligada (`slack.enabled` = `true`))* | Como o Novomodelo cobra a folga: `per_unit` na `RHE` (penalidade por MWh de violação, igual em estágio semanal e mensal) e no `HV` (volume do estágio em hm³: a penalidade é por hm³ de violação, sem multiplicar pelas horas); `per_hour` em `RE`, `HQ`, LIBs e `RI_ANDE` (penalidade × horas da restrição). |
| `expressions[].name` | `lib_restricao-eletrica-especial*.csv` › `EXPRESSAO-ELETRICA · identificador_expressao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO · codigo_restricao` *(derivado; condicional: somente quando a expressão ou a condição de alguma restrição emitida do arquivo LIBs alcança uma expressão elétrica que não é aritmética só sobre dados, ou um `re(R)`)* | Primeiro, por código e nome, cada expressão alcançada que não é aritmética só sobre dados (essas vão para `generic_parameters.json`): o identificador sem espaços laterais, saneado como descrito acima. Depois, por código, um `restriction_<R>_formula` por restrição `R` que algum `re(R)` alcançado lê. |
| `expressions[].expression` | `lib_restricao-eletrica-especial*.csv` › `EXPRESSAO-ELETRICA · formula`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA · formula`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO · formula` *(derivado; condicional: somente quando a expressão ou a condição de alguma restrição emitida do arquivo LIBs alcança uma expressão elétrica que não é aritmética só sobre dados, ou um `re(R)`)* | A fórmula da expressão traduzida; num `restriction_<R>_formula`, a fórmula (o lado esquerdo, na inequação) da restrição `R` traduzida. |

### `constraints/generic_constraint_bounds.parquet`

**Lê:** `lib_restricao-eletrica-especial*.csv` (opcional), `dadger.rvN` (`SB`, `CT`, `UH`, `DP`, `DT`, `RE`, `LU`, `FU`, `FT`, `FI`, `FE`, `CI`, `CE`, `HQ`, `LQ`, `CQ`, `HV`, `LV`, `CV`, `HE`, `CM`, `CD`, `IA`, `UE`, `RI`, `AC`), `dadgnl.rvN` (opcional) (`GL`, `TG`), `hidr.dat`  
**Quando:** somente quando ao menos uma restrição especial (RE com vários termos ou com termo `FE`, RHQ/RHV ou RHE) não se reduz a um limite de entidade e sobrevive como restrição genérica, quando Itaipu é operada e o `RI` declara `carga_ande` positiva, ou quando alguma restrição do arquivo LIBs de restrições elétricas vale em algum estágio e patamar  
**Código:** `src/novomodelo_bridge/decomp/converters/constraints.py`

Uma linha por (restrição genérica, estágio, patamar) com limite em pelo menos um lado; a direção é codificada por qual extremo está preenchido (`>=` só inferior, `<=` só superior, `==` ambos iguais). As linhas das restrições do arquivo LIBs de restrições elétricas vêm depois, em ordem de id, estágio e patamar, com a linha sem patamar primeiro. Elas são o horizonte de cada trecho: há linha só nas células em que o trecho vale, as de uma inequação sem nenhum lado, o que só ativa a restrição, e as de uma fórmula com o seu limite. Na fórmula, uma célula sem limite em nenhum lado fica sem linha, e a linha de limite de um patamar sem nenhum lado deixa esse patamar sem linha em vez de herdar a de todos os patamares do estágio.

| Coluna | Origem | Transformação |
| --- | --- | --- |
| `constraint_id` | `dadger.rvN` › `RE` › `codigo_restricao`, `dadger.rvN` › `HQ` › `codigo_restricao`, `dadger.rvN` › `HV` › `codigo_restricao`, `dadger.rvN` › `HE` › `codigo_restricao`, `dadger.rvN` › `RI` › `carga_ande`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · codigo_restricao`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · codigo_restricao` *(derivado)* | O `constraints[].id` de `generic_constraints.json`; linhas na ordem de emissão das restrições, e as das restrições do arquivo LIBs depois, em ordem de id. |
| `stage_id` | `dadger.rvN` › `RE` › `estagio_inicial`, `dadger.rvN` › `RE` › `estagio_final`, `dadger.rvN` › `LU` › `estagio`, `dadger.rvN` › `HQ` › `estagio_inicial`, `dadger.rvN` › `HQ` › `estagio_final`, `dadger.rvN` › `LQ` › `estagio`, `dadger.rvN` › `HV` › `estagio_inicial`, `dadger.rvN` › `HV` › `estagio_final`, `dadger.rvN` › `LV` › `estagio`, `dadger.rvN` › `HE` › `estagio`, `dadger.rvN` › `RI` › `carga_ande`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-HORIZONTE-PERIODO · estagio_inicio`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-HORIZONTE-PERIODO · estagio_fim`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-HORIZONTE-DATA · data_inicio`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-HORIZONTE-DATA · data_fim`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · estagio_inicio`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · estagio_fim`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · data_inicio`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · data_fim`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · estagio_inicio`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · estagio_fim`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · estagio_inicio`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · estagio_fim`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · data_inicio`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · data_fim`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · estagio_inicio`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · estagio_fim` *(derivado)* | Índice 0-based (`estagio` − 1). `RE`/`HQ`/`HV`: cada estágio de `estagio_inicial` a `estagio_final`, com o limite `LU`/`LQ`/`LV` esparso herdado adiante (estágios antes da primeira declaração herdam a primeira). `HE`: os estágios com linha `HE`. `RI_ANDE`: os estágios com `carga_ande` positiva em algum patamar. Restrição do arquivo LIBs: os estágios em que o trecho tem célula, dentro do horizonte da restrição (todo o estudo quando ela não declara horizonte) e com o tratamento de violação do trecho (período − 1; no card por data, do estágio que contém a data de início ao que contém a data de fim, inclusive). |
| `block_id` | `dadger.rvN` › `LU` › `limite_inferior`, `dadger.rvN` › `LQ` › `limite_inferior`, `dadger.rvN` › `DP` › `numero_patamares`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · patamar`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · patamar`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · patamar`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · patamar`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · patamar` *(derivado)* | Famílias por patamar (`RE`, `HQ`, `RI_ANDE`): índice 0-based do patamar, limitado ao número de patamares do estágio no calendário (um slot além disso é descartado). Famílias por estágio (`HV`, `HE`): nulo. Restrição do arquivo LIBs: nulo, numa só linha do estágio, quando o trecho vale em todos os patamares do estágio e é uma inequação, ou uma fórmula cujos limites não têm linha de patamar nesse estágio; senão, uma linha por célula, com o índice 0-based do patamar (patamar − 1). Um patamar fora dos patamares do estágio, numa linha de limite ou de override, interrompe a conversão. |
| `bound_lower` | `dadger.rvN` › `LU` › `limite_inferior`, `dadger.rvN` › `FT` › `coeficiente`, `dadger.rvN` › `LQ` › `limite_inferior`, `dadger.rvN` › `LV` › `limite_inferior`, `dadger.rvN` › `CV` › `coeficiente`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `dadger.rvN` › `AC` › `VOLMIN · volume`, `dadger.rvN` › `AC` › `VOLMAX · volume`, `dadger.rvN` › `HE` › `limite`, `dadger.rvN` › `HE` › `tipo_limite`, `dadger.rvN` › `RI` › `carga_ande`, `dadgnl.rvN` › `GL` › `geracao`, `dadgnl.rvN` › `GL` › `duracao`, `dadgnl.rvN` › `TG` › `inflexibilidade, disponibilidade`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · limite_inferior`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · limite_inferior` | `RE`/`HQ`: `limite_inferior` do patamar (nulo quando em branco); numa `RE`, menos o coeficiente vezes a geração comandada de cada termo `FT` sobre térmica GNL do `dadgnl` (média das semanas `GL` do estágio ponderada pela `duracao` do patamar, cada semana limitada à `inflexibilidade` e à `disponibilidade` do `TG` no patamar), termo que sai da soma; um estágio em que o termo vale sem semana `GL` interrompe a conversão. `HV`: `limite_inferior` do `LV` mais `Σ cᵢ·volume_minimo` efetivo das usinas com termo `VARM` no estágio, pois o `LV` é relativo ao volume útil e `hydro_storage` é absoluto; os termos `VDEF`/`VDES`/`VBOM` não deslocam o limite. `HE`: `limite` (MWmês, potência média do estágio) vezes as horas do estágio, em MWh, quando `tipo_limite` = 1 (outro valor trata como absoluto, com aviso); 0.0 com `tipo_limite` = 2, cujo limite está na expressão, nos estágios do registro. O caso prende a térmica GNL só ao compromisso do estágio, não ao `GL` de cada patamar, e seu despacho num patamar pode diferir da geração tirada do limite: a nota `decomp-re-gnl-patamar-values` lista os estágios em que essa geração difere entre patamares. `RI_ANDE`: a `carga_ande` do patamar, herdada adiante entre estágios como na carga do submercado; um patamar sem carga fica sem linha. Restrição do arquivo LIBs: na forma `FORMULA`, o `limite_inferior` da linha de limite do patamar, senão o da linha de todos os patamares do estágio, sem arredondar, com a sentinela ±1E+31 de lado sem limite como nulo; na inequação, nulo, porque a linha só ativa a restrição. |
| `bound_upper` | `dadger.rvN` › `LU` › `limite_superior`, `dadger.rvN` › `FT` › `coeficiente`, `dadger.rvN` › `LQ` › `limite_superior`, `dadger.rvN` › `LV` › `limite_superior`, `dadger.rvN` › `CV` › `coeficiente`, `hidr.dat` › `volume_minimo`, `dadger.rvN` › `AC` › `VOLMIN · volume`, `dadger.rvN` › `RI` › `carga_ande`, `dadgnl.rvN` › `GL` › `geracao`, `dadgnl.rvN` › `GL` › `duracao`, `dadgnl.rvN` › `TG` › `inflexibilidade, disponibilidade`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · limite_superior`, `lib_restricao-eletrica-especial*.csv` › `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · limite_superior` | `RE`/`HQ`: `limite_superior` do patamar (nulo quando em branco), com o mesmo desconto da geração GNL comandada que `bound_lower` numa `RE`. `HV`: `limite_superior` do `LV` mais o mesmo deslocamento `Σ cᵢ·volume_minimo` efetivo. `HE`: sempre nulo, o `limite` é só inferior. `RI_ANDE`: nulo. Restrição do arquivo LIBs: como `bound_lower`, com o `limite_superior`. |

### `constraints/generic_parameters.json`

**Lê:** `dadger.rvN` (`HE`, `CM`, `UH`, `AC`, `EZ`, `FU`, `FT`, `FI`, `FE`, `CQ`, `CV`, `DP`, `SB`, `RI`, `PQ`), `hidr.dat`, `lib_restricao-eletrica-especial*.csv` (opcional)  
**Quando:** somente quando alguma expressão de restrição genérica referencia um parâmetro (uma restrição de energia armazenada `HE`/`CM` (RHE) que sobrevive e referencia ao menos um reservatório, ou um termo de `RE`/`RHQ`/`RHV` cujo coeficiente muda entre os estágios da restrição) ou quando as restrições elétricas do arquivo LIBs leem ao menos um apelido, termo de dado ou expressão só de dados  
**Esquema:** [generic_parameters.schema.json](https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/generic_parameters.schema.json) · **Código:** `src/novomodelo_bridge/decomp/converters/scalar_parameters.py`

Declara, para cada usina convertida, os parâmetros calculados pelo Novomodelo `@rho_eq_h{id}`, `@rho_acum_h{id}`, `@rho_eq_mwh_h{id}`, `@rho_acum_mwh_h{id}`, `@earm_max_mwh_h{id}`, `@min_storage_h{id}` e `@max_storage_h{id}` usados em expressões de restrições genéricas; a RHE usa o `rho_acum_mwh` (produtibilidade acumulada integrada no volume, em MWh/hm³) e o `earm_max_mwh` (energia útil máxima, em MWh) quando a cadeia energética do reservatório é a sua rota hídrica. Declara também, por restrição RHE com `tipo_limite` = 2, a fração `pct_rhe{código}` por estágio; para cada reservatório cuja cadeia energética difere da rota hídrica do `hydros.json` (`AC JUSENA`) ou é cortada por um registro `EZ`, ou cujo `AC` fixa um nível que muda entre os estágios, os parâmetros de expressão da sua parcela de energia armazenada; para cada usina fora da configuração nessa cadeia, a sua produtibilidade por estágio `rho_eq_mwh_plant{código}`; para cada reservatório cujo `AC` fixa um nível que muda entre os estágios, o fator por estágio `storage_free_h{id}`; e, para cada termo de `RE`/`RHQ`/`RHV` cujo coeficiente muda entre os estágios da restrição (ou que entra nela depois do primeiro estágio), o coeficiente por estágio `coef_<família><código>_t<termo>`. Por fim, depois de todas essas entradas e sem mudar os ids delas, acrescenta as das restrições elétricas do arquivo LIBs (ver `constraints/generic_constraints.json`): um `per_stage_block` por apelido (`ALIAS-ELETRICO`) e por termo de dado (`carga_ande`, do `RI`, e `peq_<nome do PQ>_<nome do SB>`, de uma série `PQ`) que a expressão ou a condição de alguma restrição elétrica emitida alcança, e um `expression` por expressão elétrica alcançada que é aritmética só sobre dados.

| Campo | Origem | Transformação |
| --- | --- | --- |
| `scalar_parameters[].id` | — *(derivado)* | Sequencial 0-based: sete por usina, em ordem crescente de id hidráulico, seguidos dos coeficientes por estágio (ordem `RE` → `HQ`/`HV`), das frações `pct_rhe{código}`, das produtibilidades `rho_eq_mwh_plant{código}` e dos fatores `storage_free_h{id}` (ordem dos registros `HE`) e dos parâmetros de expressão das parcelas de energia armazenada; por fim, as entradas das restrições elétricas: apelidos por código e nome, termos de dado por nome e expressões só de dados por código e nome. |
| `scalar_parameters[].name` | `dadger.rvN` › `UH` › `codigo_usina`, `lib_restricao-eletrica-especial*.csv` › `ALIAS-ELETRICO · identificador_alias`, `lib_restricao-eletrica-especial*.csv` › `EXPRESSAO-ELETRICA · identificador_expressao`, `dadger.rvN` › `PQ` › `nome`, `dadger.rvN` › `SB` › `nome_submercado`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX` *(derivado)* | `rho_eq_h{id}`, `rho_acum_h{id}`, `rho_eq_mwh_h{id}`, `rho_acum_mwh_h{id}`, `earm_max_mwh_h{id}`, `min_storage_h{id}` ou `max_storage_h{id}`, com o id da usina convertida (o `codigo_usina` de `UH`); `pct_rhe{código}` com o código do `HE`; `coef_re{código}_t{k}`, `coef_hq{código}_t{k}` ou `coef_hv{código}_t{k}` com o código da restrição e o índice 0-based `k` do termo; `rho_eq_mwh_plant{código}` com o código `hidr` de uma usina fora da configuração; nas parcelas de energia armazenada, `rho_chain_mwh_h{id}` com o id da primeira usina da cadeia e `earm_max_chain_mwh_h{id}` e `earm_max_ez_mwh_h{id}` com o id do reservatório e, no reservatório cujo `AC` fixa um nível que muda entre os estágios, `storage_free_h{id}` (`per_stage`, 0 no estágio em que o `AC` fixa o nível, 1 nos demais), `rho_free_mwh_h{id}` e `rho_free_ez_mwh_h{id}`, também com o id do reservatório; nas entradas elétricas, o nome que os textos do deck citam (o identificador do apelido ou da expressão, `carga_ande` ou `peq_<nome do PQ>_<nome do SB>`), saneado como em `generic_constraints.json`. |
| `scalar_parameters[].kind` | `dadger.rvN` › `HE` › `tipo_limite`, `lib_restricao-eletrica-especial*.csv` › `EXPRESSAO-ELETRICA · formula` *(derivado)* | `computed` para os sete parâmetros de usina; `per_stage` para as frações `pct_rhe{código}`, os coeficientes `coef_…`, as produtibilidades `rho_eq_mwh_plant{código}` e os fatores `storage_free_h{id}`; `expression` para as parcelas de energia armazenada e para as expressões elétricas só de dados; `per_stage_block` para os apelidos e os termos de dado elétricos. |
| `scalar_parameters[].computed_spec.tag` | — *(constante)* | `equivalent_productivity` (ρ_eq pontual), `accumulated_productivity` (ρ_acum pontual), `integrated_equivalent_productivity_mwh_per_hm3` e `integrated_accumulated_productivity_mwh_per_hm3` (ρ integrado no volume útil em MWh/hm³) `max_stored_energy_mwh` (energia armazenada útil máxima em MWh) e `min_storage`/`max_storage` (faixa de armazenamento da usina em hm³). |
| `scalar_parameters[].computed_spec.hydro_id` | `dadger.rvN` › `UH` › `codigo_usina` *(derivado)* | Id da usina a que o parâmetro calculado se refere (o `codigo_usina` de `UH`). |
| `scalar_parameters[].values[][]` | `dadger.rvN` › `HE` › `tipo_limite`, `dadger.rvN` › `HE` › `limite`, `dadger.rvN` › `FU` › `coeficiente`, `dadger.rvN` › `FU` › `estagio`, `dadger.rvN` › `FT` › `coeficiente`, `dadger.rvN` › `FT` › `estagio`, `dadger.rvN` › `FI` › `coeficiente`, `dadger.rvN` › `FI` › `estagio`, `dadger.rvN` › `FE` › `coeficiente`, `dadger.rvN` › `FE` › `estagio`, `dadger.rvN` › `CQ` › `coeficiente`, `dadger.rvN` › `CQ` › `estagio`, `dadger.rvN` › `CV` › `coeficiente`, `dadger.rvN` › `CV` › `estagio`, `dadger.rvN` › `AC` › `JUSENA`, `hidr.dat` › `produtibilidade_especifica`, `hidr.dat` › `volume_minimo`, `hidr.dat` › `volume_maximo`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX` *(derivado; condicional: somente nas entradas `per_stage` (`pct_rhe{código}`, `coef_…`, `rho_eq_mwh_plant{código}` e `storage_free_h{id}`))* | Pares [estágio, valor] para todos os estágios. `pct_rhe{código}`: o `limite` (%) do `HE` dividido por 100 nos estágios do registro, 0 nos demais. `coef_…`: o coeficiente do termo declarado no estágio mais recente até aquele estágio, 0 antes da primeira declaração do termo, como o modelo de origem lê. `rho_eq_mwh_plant{código}`: a produtibilidade da usina fora da configuração que um `AC JUSENA` põe na cadeia energética (como COMP PAF-MOX), calculada como a de uma usina operada, em MWh/hm³ (× 10⁶/3600). `storage_free_h{id}`: 0 no estágio em que o `AC` fixa o nível do reservatório (`AC VOLMIN` igual a `AC VOLMAX`, com ou sem `AC COTVOL`), 1 nos demais, inclusive no estágio só com `AC COTVOL`. |
| `scalar_parameters[].expression` | `dadger.rvN` › `UH` › `codigo_ree`, `dadger.rvN` › `AC` › `JUSENA`, `dadger.rvN` › `EZ` › `codigo_usina`, `dadger.rvN` › `EZ` › `volume`, `hidr.dat` › `codigo_usina_jusante`, `dadger.rvN` › `AC` › `NUMJUS`, `dadger.rvN` › `AC` › `VOLMIN`, `dadger.rvN` › `AC` › `VOLMAX`, `lib_restricao-eletrica-especial*.csv` › `EXPRESSAO-ELETRICA · formula` *(derivado; condicional: somente nas entradas `expression`, de reservatórios cuja cadeia energética difere da rota hídrica, é cortada por um registro `EZ` ou cujo `AC` fixa um nível que muda entre os estágios, e de expressões elétricas só de dados)* | Aritmética sobre os parâmetros calculados. A cadeia energética de uma usina segue o `AC JUSENA` onde declarado e, nas demais, a jusante operada (`codigo_usina_jusante` com `AC NUMJUS`). Um reservatório com registro `EZ` tem a cadeia cortada onde ela sai do seu REE; sem registro `EZ` próprio, a cadeia vai até o fim, qualquer que seja o registro das demais usinas. `rho_chain_mwh_h{id}`: soma dos `@rho_eq_mwh_h<c>` das usinas da cadeia (e de `@rho_eq_mwh_plant<código>` para usina fora da configuração), com o trecho final que coincide com a rota hídrica do `hydros.json` lido como `@rho_acum_mwh_h<c>`; uma cadeia de uma só usina usa o `@rho_eq_mwh_h<id>` direto. `earm_max_chain_mwh_h{id}`: `(@max_storage_h{id} - @min_storage_h{id}) * <produtibilidade>`. `earm_max_ez_mwh_h{id}`: `<EZ / 100> * (@max_storage_h{id} - @min_storage_h{id}) * <produtibilidade da cadeia da primeira usina abaixo do corte>`, com o fator omitido quando o `EZ` é 100. Reservatório cujo `AC` fixa o nível (`AC VOLMIN` igual a `AC VOLMAX`) em ao menos um estágio, com faixa declarada em `system/hydros.json` de mais de um volume porque o nível muda entre os estágios: `rho_free_mwh_h{id}` é a produtibilidade da parcela vezes `@storage_free_h{id}` (`@<nome> * @storage_free_h{id}`, ou `(<soma>) * @storage_free_h{id}` quando a produtibilidade é uma soma), também quando a cadeia é a rota hídrica, e valora `earm_max_chain_mwh_h{id}`; `rho_free_ez_mwh_h{id}` é a produtibilidade da cadeia da primeira usina abaixo do corte vezes `@storage_free_h{id}` e valora `earm_max_ez_mwh_h{id}`. A parcela tem assim volume útil zero em todo estágio em que o `AC` fixa o nível, como no DECOMP; com o nível constante a faixa declarada já é um ponto e a parcela não muda. Expressão elétrica: a fórmula traduzida como em `generic_constraints.json`, só com números, sinais, parênteses, `+ - * /` e `@nome` de apelidos, termos de dado e outras expressões só de dados; um ciclo entre expressões interrompe a conversão. |
| `scalar_parameters[].block_values[][]` | `lib_restricao-eletrica-especial*.csv` › `ALIAS-ELETRICO-VALOR-PERIODO-PATAMAR · estagio_inicio`, `lib_restricao-eletrica-especial*.csv` › `ALIAS-ELETRICO-VALOR-PERIODO-PATAMAR · estagio_fim`, `lib_restricao-eletrica-especial*.csv` › `ALIAS-ELETRICO-VALOR-PERIODO-PATAMAR · patamar`, `lib_restricao-eletrica-especial*.csv` › `ALIAS-ELETRICO-VALOR-PERIODO-PATAMAR · valor`, `dadger.rvN` › `RI` › `carga_ande`, `dadger.rvN` › `PQ` › `geracao_k`, `dadger.rvN` › `DP` › `numero_patamares` *(derivado; condicional: somente nas entradas `per_stage_block`, dos apelidos e termos de dado elétricos)* | Triplas [estágio, patamar, valor], 0-based, para todo estágio e patamar do estudo. Apelido: o valor do patamar ou, sem ele, o valor de todos os patamares do estágio (`patamar` em branco); uma linha que cobre vários períodos vale em cada estágio do intervalo. `carga_ande`: os MW do `RI` (`carga_ande_k`); `peq_*`: os MW do `PQ` (`geracao_k`, em branco lido como 0); ambos herdam adiante o último estágio declarado. Uma célula sem valor que alguma restrição lê interrompe a conversão, com o nome e as células na mensagem; uma célula sem valor que nenhuma restrição lê é escrita como 0.0, com o aviso `decomp-electrical-unread-cells-filled`. A carga da ANDE continua somada ao barramento do submercado de Itaipu em `scenarios/load_*`; o parâmetro só fornece o valor às fórmulas. |

### `boundary/`

**Lê:** `cortesh.dat` (opcional), `cortes*.dat` (opcional), `dadger.rvN` (`FC`, `CX`, `SB`, `CT`, `UH`, `VM`, `DF`, `DP`, `DT`, `AC`), `dadgnl.rvN` (opcional) (`TG`, `GL`, `GS`), `vazoes.rvN`, `hidr.dat`  
**Quando:** escrito por padrão pela CLI após a conversão, quando o deck declara `cortesh.dat` e `cortes*.dat` (registro `FC` ou busca por nome) e o novomodelo-python instalado passa na sonda de escrita e releitura do checkpoint; `--no-fcf` e `--dry-run` pulam a importação, e um deck sem os dois arquivos de cortes converte sem fronteira: com uma nota informativa quando não tem registro `FC`, com um aviso quando seus registros `FC` nomeiam arquivos ausentes  
**Código:** `src/novomodelo_bridge/decomp/fcf/importer.py`

Importa a função de custo futuro de fronteira do modelo de origem: lê o cabeçalho `cortesh.dat` e os cortes do estágio de acoplamento em `cortes*.dat`, executa uma iteração do novomodelo sobre uma cópia do caso para ler o manifesto de estados terminal e mapeia sobre ele cada corte, escrito pelo modelo de origem por mês médio de 730,5 h. Cada usina convertida recebe os termos da sua própria linha do corte, da linha do complexo `CX` que a contém ou, na falta das duas, da primeira usina a jusante que tenha linha (regra inferida do relato do modelo de origem, não do manual); só um reservatório (`tipo_regulacao` `M` ou `S` em `hidr.dat`) recebe o termo de armazenamento, e só pela própria linha ou pelo complexo, cobrado acima do volume mínimo efetivo; um reservatório que o caso não opera no último estágio (usina marcada `NW`, ou usina em enchimento de volume morto cujo campo 7 do `UH` fica após o último estágio) não recebe o termo de armazenamento, e os seus termos de vazão defasada permanecem; a conversão lista essas usinas em enchimento, com o β da linha do corte, no aviso `boundary-fcf-filling-storage-unpriced`. Os termos de vazão defasada são avaliados no posto de acoplamento (`AC NPOSNW`, senão `AC NUMPOS`, senão o `posto` de `hidr.dat`, cada um no último estágio) sobre as tabelas de `vazoes` com postos artificiais, sem desconto de média; a diferença para a vazão de operação nos estágios determinísticos e os termos de usinas do corte ausentes do caso entram como constante no RHS. No último estágio, onde variam por cenário, essa diferença e a vazão de acoplamento de cada usina do corte ausente do caso vão para uma usina auxiliar de acoplamento (ver `hydros[].id`), sem armazenamento, turbinamento nem geração e com vertimento livre, cuja vazão é a diferença somada a uma constante que a mantém não negativa, descontada no RHS; a auxiliar recebe os termos de vazão defasada da linha do corte da sua usina. A conversão as lista, com a maior diferença de cada uma, na nota `boundary-fcf-coupling-auxiliary-plants`. Os termos GNL vão para o anel antecipado: cada slot é cobrado pelos preços por patamar do mês de entrega (mês contado pelo `GS`), ponderados pelas durações de patamar de `cortesh.dat`, e as entregas já comandadas (`GL` após o horizonte) entram como constante no RHS. A água ainda em trânsito para uma usina ao fim do estudo (tempo de viagem `VI`) recebe o termo de armazenamento da usina quando ela o tem e, senão, o seu primeiro termo de vazão defasada por hm³: é a regra do canal que o CEPEL documenta para a FCF do DECOMP usada pelo DESSEM; o DECOMP não valora essa água na fronteira com o NEWAVE, então o custo de fronteira difere do dele pelo valor da água em trânsito. Grava `boundary/{manifest.bin, cuts/, basis/}` via novomodelo-python e reescreve `config.json`, apontando `policy.boundary` (`path = "boundary"`) para o checkpoint; as janelas `recent_inflows` de `boundary_conditions.json` são gravadas pela conversão, não pela importação; o caso deve ser executado com `novomodelo run <caso> --output <caso>`.

## Índice por origem

Para cada arquivo do deck (e, no DECOMP, cada registro): o que ele alimenta e o que nele ainda não é convertido.

### `dadger.rvN` › `AC`

**Estado:** convertido em parte. **Lido por:** 13 arquivos gerados; ver a visão geral.

- `VOLMIN, VOLMAX` → `boundary_conditions.json` › `hydros[].storage_hm3`
- `NPOSNW` → `boundary_conditions.json` › `hydros[].recent_inflows[].value_m3s`
- `NUMPOS` → `boundary_conditions.json` › `hydros[].recent_inflows[].value_m3s`
- `VOLMIN` → `constraints/generic_parameters.json` › `scalar_parameters[].name`
- `VOLMAX` → `constraints/generic_parameters.json` › `scalar_parameters[].name`
- `JUSENA` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `VOLMIN` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `VOLMAX` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `JUSENA` → `constraints/generic_parameters.json` › `scalar_parameters[].expression`
- `NUMJUS` → `constraints/generic_parameters.json` › `scalar_parameters[].expression`
- `VOLMIN` → `constraints/generic_parameters.json` › `scalar_parameters[].expression`
- `VOLMAX` → `constraints/generic_parameters.json` › `scalar_parameters[].expression`
- `NUMJUS` → `system/hydros.json` › `hydros[].downstream_id`
- `VOLMIN` → `system/hydros.json` › `hydros[].reservoir.min_storage_hm3`
- `VOLMAX` → `system/hydros.json` › `hydros[].reservoir.min_storage_hm3`
- `COTVOL` → `system/hydros.json` › `hydros[].reservoir.min_storage_hm3`
- `VOLMIN` → `system/hydros.json` › `hydros[].reservoir.max_storage_hm3`
- `VOLMAX` → `system/hydros.json` › `hydros[].reservoir.max_storage_hm3`
- `COTVOL` → `system/hydros.json` › `hydros[].reservoir.max_storage_hm3`
- `COTVOL` → `system/hydros.json` › `hydros[].generation.model`
- `PROESP` → `system/hydros.json` › `hydros[].generation.model`
- `NUMCON` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `NUMMAQ` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `VAZEFE` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `POTEFE` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `ALTEFE` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `COTVOL` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `VOLMIN` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `VOLMAX` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `PROESP` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `JUSMED` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `PERHID` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `NUMJUS` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `NUMPOS` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `NUMCON` → `system/hydros.json` › `hydros[].generation.max_generation_mw`
- `NUMMAQ` → `system/hydros.json` › `hydros[].generation.max_generation_mw`
- `POTEFE` → `system/hydros.json` › `hydros[].generation.max_generation_mw`
- `NUMCON` → `system/hydros.json` › `hydros[].unit_groups[].id`
- `NUMCON` → `system/hydros.json` › `hydros[].unit_groups[].max_generation_mw`
- `NUMMAQ` → `system/hydros.json` › `hydros[].unit_groups[].max_generation_mw`
- `POTEFE` → `system/hydros.json` › `hydros[].unit_groups[].max_generation_mw`
- `NUMCON` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `NUMMAQ` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `VAZEFE` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `POTEFE` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `ALTEFE` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `COTVOL` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `VOLMIN` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `VOLMAX` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `PROESP` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `JUSMED` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `PERHID` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `NUMJUS` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `NUMPOS` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `PROESP` → `system/hydros.json` › `hydros[].specific_productivity_mw_per_m3s_per_m`
- `PROESP` → `system/hydros.json` › `hydros[].efficiency.value`
- `JUSMED` → `system/hydros.json` › `hydros[].tailrace.coefficients[]`
- `NUMPOS` → `system/hydros.json` › `hydros[].tailrace_flow.incremental_inflow_influences[].hydro_id`
- `PERHID` → `system/hydros.json` › `hydros[].hydraulic_losses.type`
- `PERHID` → `system/hydros.json` › `hydros[].hydraulic_losses.value`
- `PERHID` → `system/hydros.json` › `hydros[].hydraulic_losses.value_m`
- `COFEVA` → `system/hydros.json` › `hydros[].evaporation.coefficients_mm[]`
- `VOLMIN` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `VOLMAX` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `COTVOL` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `DESVIO` → `system/hydros.json` › `hydros[].diversion.downstream_id`
- `DESVIO` → `system/hydros.json` › `hydros[].diversion.max_flow_m3s`
- `COTVOL` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].start_stage_id`
- `VOLMIN` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].start_stage_id`
- `VOLMAX` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].start_stage_id`
- `COTVOL` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].end_stage_id`
- `VOLMIN` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].end_stage_id`
- `VOLMAX` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].end_stage_id`
- `COTVOL` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].model`
- `PROESP` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].model`
- `VOLMIN` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `VOLMAX` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `COTVOL` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `VOLMIN` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `VOLMAX` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `COTVOL` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `NUMPOS` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.spillage_fit_max_m3s`
- `NUMCON` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `NUMMAQ` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `VAZEFE` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `POTEFE` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `ALTEFE` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `COTVOL` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `VOLMIN` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `VOLMAX` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `PROESP` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `JUSMED` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `PERHID` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `NUMJUS` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `NUMPOS` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `VOLMIN` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].reference_volume.volume_hm3`
- `VOLMAX` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].reference_volume.volume_hm3`
- `COTVOL` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].reference_volume.volume_hm3`
- `VOLMIN` → `system/hydro_geometry.parquet` › `volume_hm3`
- `VOLMAX` → `system/hydro_geometry.parquet` › `volume_hm3`
- `COTVOL` → `system/hydro_geometry.parquet` › `volume_hm3`
- `COTVOL` → `system/hydro_geometry.parquet` › `height_m`
- `VOLMIN` → `system/hydro_geometry.parquet` › `height_m`
- `VOLMAX` → `system/hydro_geometry.parquet` › `height_m`
- `COTVOL` → `system/hydro_geometry.parquet` › `area_km2`
- `VOLMIN` → `system/hydro_geometry.parquet` › `area_km2`
- `VOLMAX` → `system/hydro_geometry.parquet` › `area_km2`
- `estagio` → `system/hydro_energy_productivity.parquet` › `stage_id`
- `PROESP` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `COTVOL` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `JUSMED` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `PERHID` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `VOLMIN` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `VOLMAX` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `PROESP` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `COTVOL` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `JUSMED` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `PERHID` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `VOLMIN` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `VOLMAX` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `VAZMIN` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `NUMJUS` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `ALTEFE` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `VOLMIN` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `VOLMAX` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `COTVOL` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `VOLMIN` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `VOLMAX` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `COTVOL` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `DESVIO` → `constraints/hydro_bounds.parquet` › `min_diversion_m3s`
- `DESVIO` → `constraints/hydro_bounds.parquet` › `max_diversion_m3s`
- `NUMCON` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `NUMMAQ` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `VAZEFE` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `POTEFE` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `ALTEFE` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `COTVOL` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `VOLMIN` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `VOLMAX` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `PROESP` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `JUSMED` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `PERHID` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `NUMJUS` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `NUMPOS` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `NUMCON` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`
- `NUMMAQ` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`
- `POTEFE` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`
- `NUMPOS · codigo_posto` → `scenarios/external_inflow_scenarios.parquet` › `value_m3s`
- `NPOSNW · codigo_posto` → `scenarios/external_inflow_scenarios.parquet` › `value_m3s`
- `NUMJUS` → `constraints/generic_constraints.json` › `constraints[].expression`
- `JUSENA` → `constraints/generic_constraints.json` › `constraints[].expression`
- `VOLMIN` → `constraints/generic_constraints.json` › `constraints[].expression`
- `VOLMAX` → `constraints/generic_constraints.json` › `constraints[].expression`
- `VOLMIN · volume` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `VOLMAX · volume` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `VOLMIN · volume` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`
- `COTARE` — *adiado.* Alteração de um coeficiente do polinômio cota-área. Avisado pelo `check decomp` e pelo `convert decomp`, sem consumidor: a FPHA usa o polinômio de `hidr.dat`. Converter exige sobrepor o coeficiente na tabela efetiva usada pelo ajuste da FPHA.
- `COTVAZ` — *adiado.* Alteração de um coeficiente do polinômio cota-vazão (curva de jusante). Avisado pelo `check decomp` e pelo `convert decomp`, sem consumidor: as curvas de jusante vêm de `polinjus`. Converter exige aplicar a alteração sobre a família de `tailrace_curves.parquet` da usina.
- `NCHAVE` — *adiado.* Alteração do número da curva-chave (cota-vazão) e do nível de jusante da faixa. Avisado pelo `check decomp` e pelo `convert decomp`, sem consumidor: a seleção de família de jusante segue `polinjus`.
- `TIPERH` — *adiado.* Alteração do tipo de perdas hidráulicas. Avisado pelo `check decomp` e pelo `convert decomp`, sem consumidor: o conversor usa o `tipo_perda` de `hidr.dat`. Converter exige sobrepor o tipo na tabela efetiva antes de calcular perdas e produtibilidade.
- `VERTJU` — *adiado.* Consideração da influência do vertimento no canal de fuga. Avisado pelo `check decomp` e pelo `convert decomp`, sem consumidor: o Novomodelo não modela essa influência na cota de jusante, e o diagnóstico `fpha-spill-outside-tailrace` lê o flag do `hidr.dat` sem esta alteração.

### `dadger.rvN` › `AR`

**Estado:** convertido. **Lido por:** `stages.json`.

- `estagio, lamb, alfa` → `stages.json` › `stages[].risk_measure`
- `alfa` → `stages.json` › `stages[].risk_measure.cvar.alpha`
- `lamb` → `stages.json` › `stages[].risk_measure.cvar.lambda`

### `dadger.rvN` › `CA`

**Estado:** lido, não convertido.

- todo o registro — *adiado.* Coeficientes da família `HA`/`LA`/`CA`; ver `HA`.

### `dadger.rvN` › `CD`

**Estado:** convertido em parte. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/penalty_overrides_bus_deficit.parquet`, `penalties.json`, `system/buses.json`, `system/lines.json`.

- `custo` → `penalties.json` › `bus.deficit_segments[].cost`
- `custo` → `penalties.json` › `hydro.storage_violation_below_cost`
- `custo` → `penalties.json` › `hydro.filling_target_violation_cost`
- `custo` → `penalties.json` › `hydro.turbined_violation_below_cost`
- `custo` → `penalties.json` › `hydro.outflow_violation_below_cost`
- `custo` → `penalties.json` › `hydro.outflow_violation_above_cost`
- `custo` → `penalties.json` › `hydro.generation_violation_below_cost`
- `custo` → `penalties.json` › `hydro.fpha_violation_cost`
- `custo` → `penalties.json` › `hydro.evaporation_violation_cost`
- `custo` → `penalties.json` › `hydro.water_withdrawal_violation_cost`
- `custo` → `penalties.json` › `hydro.inflow_nonnegativity_cost`
- `codigo_curva` → `system/buses.json` › `buses[].deficit_segments[].cost`
- `custo` → `system/buses.json` › `buses[].deficit_segments[].cost`
- `estagio` → `system/buses.json` › `buses[].deficit_segments[].cost`
- `limite_superior` → `system/buses.json` › `buses[].deficit_segments[].depth_mw`
- `codigo_submercado` → `system/lines.json` › `lines[].exchange_cost`
- `codigo_submercado` → `constraints/penalty_overrides_bus_deficit.parquet` › `bus_id`
- `codigo_curva` → `constraints/penalty_overrides_bus_deficit.parquet` › `bus_id`
- `codigo_curva` → `constraints/penalty_overrides_bus_deficit.parquet` › `segment_index`
- `limite_superior` → `constraints/penalty_overrides_bus_deficit.parquet` › `depth_mw`
- `custo` → `constraints/generic_constraints.json` › `constraints[].slack.penalty`
- `nome_curva` — *não lido.* Nome da curva de déficit. Não lido; apenas identificação.

### `dadger.rvN` › `CE`

**Estado:** convertido em parte. **Lido por:** `constraints/contract_bounds.parquet`, `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `system/energy_contracts.json`.

- `numero_contrato` → `system/energy_contracts.json` › `contracts[].id`
- `nome_contrato` → `system/energy_contracts.json` › `contracts[].name`
- `codigo_submercado` → `system/energy_contracts.json` › `contracts[].bus_id`
- `custo` → `system/energy_contracts.json` › `contracts[].price_per_mwh`
- `limite_inferior` → `system/energy_contracts.json` › `contracts[].limits.min_mw`
- `limite_superior` → `system/energy_contracts.json` › `contracts[].limits.max_mw`
- `numero_contrato` → `constraints/contract_bounds.parquet` › `contract_id`
- `estagio` → `constraints/contract_bounds.parquet` › `stage_id`
- `limite_inferior` → `constraints/contract_bounds.parquet` › `min_mw`
- `limite_superior` → `constraints/contract_bounds.parquet` › `max_mw`
- `custo` → `constraints/contract_bounds.parquet` › `price_per_mwh`
- `numero_contrato` → `constraints/generic_constraints.json` › `constraints[].expression`
- `fator_perdas` — *adiado.* Fator de perdas do contrato de exportação. Lido e ignorado com o diagnóstico `contract-loss-factor-unmapped`: `energy_contracts` do Novomodelo não tem campo equivalente e o fator não é dobrado no preço nem nos limites.

### `dadger.rvN` › `CI`

**Estado:** convertido em parte. **Lido por:** `constraints/contract_bounds.parquet`, `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `system/energy_contracts.json`.

- `numero_contrato` → `system/energy_contracts.json` › `contracts[].id`
- `nome_contrato` → `system/energy_contracts.json` › `contracts[].name`
- `codigo_submercado` → `system/energy_contracts.json` › `contracts[].bus_id`
- `custo` → `system/energy_contracts.json` › `contracts[].price_per_mwh`
- `limite_inferior` → `system/energy_contracts.json` › `contracts[].limits.min_mw`
- `limite_superior` → `system/energy_contracts.json` › `contracts[].limits.max_mw`
- `numero_contrato` → `constraints/contract_bounds.parquet` › `contract_id`
- `estagio` → `constraints/contract_bounds.parquet` › `stage_id`
- `limite_inferior` → `constraints/contract_bounds.parquet` › `min_mw`
- `limite_superior` → `constraints/contract_bounds.parquet` › `max_mw`
- `custo` → `constraints/contract_bounds.parquet` › `price_per_mwh`
- `numero_contrato` → `constraints/generic_constraints.json` › `constraints[].expression`
- `fator_perdas` — *adiado.* Fator de perdas do contrato de importação; mesmo tratamento do `CE`.

### `dadger.rvN` › `CM`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/generic_parameters.json`.

- `codigo_ree` → `constraints/generic_constraints.json` › `constraints[].expression`
- `coeficiente` → `constraints/generic_constraints.json` › `constraints[].expression`

### `dadger.rvN` › `CQ`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/generic_parameters.json`, `constraints/hydro_bounds.parquet`, `constraints/pumping_bounds.parquet`, `system/hydros.json`.

- `coeficiente` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `estagio` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `codigo_usina` → `constraints/pumping_bounds.parquet` › `pumping_station_id`
- `coeficiente` → `constraints/pumping_bounds.parquet` › `min_m3s`
- `coeficiente` → `constraints/pumping_bounds.parquet` › `max_m3s`
- `codigo_usina` → `system/hydros.json` › `hydros[].diversion.downstream_id`
- `tipo` → `system/hydros.json` › `hydros[].diversion.downstream_id`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `tipo` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `max_outflow_m3s`
- `tipo` → `constraints/hydro_bounds.parquet` › `max_outflow_m3s`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `max_outflow_m3s`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `min_turbined_m3s`
- `tipo` → `constraints/hydro_bounds.parquet` › `min_turbined_m3s`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `min_turbined_m3s`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `tipo` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `min_diversion_m3s`
- `tipo` → `constraints/hydro_bounds.parquet` › `min_diversion_m3s`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `min_diversion_m3s`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `max_diversion_m3s`
- `tipo` → `constraints/hydro_bounds.parquet` › `max_diversion_m3s`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `max_diversion_m3s`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `min_spillage_m3s`
- `tipo` → `constraints/hydro_bounds.parquet` › `min_spillage_m3s`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `min_spillage_m3s`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `max_spillage_m3s`
- `tipo` → `constraints/hydro_bounds.parquet` › `max_spillage_m3s`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `max_spillage_m3s`
- `codigo_usina` → `constraints/generic_constraints.json` › `constraints[].expression`
- `tipo` → `constraints/generic_constraints.json` › `constraints[].expression`
- `coeficiente` → `constraints/generic_constraints.json` › `constraints[].expression`
- `estagio` → `constraints/generic_constraints.json` › `constraints[].expression`

### `dadger.rvN` › `CS`

**Estado:** não lido.

- todo o registro — *não lido.* Habilita a consistência de dados do DECOMP. Sem contrapartida.

### `dadger.rvN` › `CT`

**Estado:** convertido. **Lido por:** 29 arquivos gerados; ver a visão geral.

- `codigo_usina` → `system/thermals.json` › `thermals[].id`
- `nome_usina` → `system/thermals.json` › `thermals[].name`
- `codigo_submercado` → `system/thermals.json` › `thermals[].bus_id`
- `cvu` → `system/thermals.json` › `thermals[].cost_per_mwh`
- `inflexibilidade` → `system/thermals.json` › `thermals[].generation.min_mw`
- `disponibilidade` → `system/thermals.json` › `thermals[].generation.max_mw`
- `codigo_usina` → `constraints/thermal_bounds.parquet` › `thermal_id`
- `estagio` → `constraints/thermal_bounds.parquet` › `stage_id`
- `cvu` → `constraints/thermal_bounds.parquet` › `block_id`
- `inflexibilidade` → `constraints/thermal_bounds.parquet` › `min_generation_mw`
- `disponibilidade` → `constraints/thermal_bounds.parquet` › `max_generation_mw`
- `cvu` → `constraints/thermal_bounds.parquet` › `cost_per_mwh`

### `dadger.rvN` › `CV`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/generic_parameters.json`, `constraints/hydro_bounds.parquet`.

- `coeficiente` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `estagio` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `tipo` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `tipo` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `codigo_usina` → `constraints/generic_constraints.json` › `constraints[].expression`
- `tipo` → `constraints/generic_constraints.json` › `constraints[].expression`
- `coeficiente` → `constraints/generic_constraints.json` › `constraints[].expression`
- `estagio` → `constraints/generic_constraints.json` › `constraints[].expression`
- `coeficiente` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `coeficiente` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`

### `dadger.rvN` › `CX`

**Estado:** convertido. **Lido por:** `boundary/`, `scenarios/external_inflow_scenarios.parquet`.

- `codigo_newave, codigo_decomp` → `scenarios/external_inflow_scenarios.parquet` › `value_m3s`

### `dadger.rvN` › `DA`

**Estado:** não lido.

- todo o registro — *não lido.* Retiradas de água para outros usos (desvios) por UHE: usina de retirada, usina de retorno, vazão desviada, percentual de retorno e custo, por estágio. Não lido. Converter exige mapear a retirada para o canal de desvio da usina no Novomodelo e o retorno como afluência à usina de destino.

### `dadger.rvN` › `DF`

**Estado:** convertido. **Lido por:** `boundary/`, `boundary_conditions.json`, `constraints/hydro_bounds.parquet`, `system/hydros.json`.

- `codigo_usina` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `vazao_defluente_minima` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`

### `dadger.rvN` › `DP`

**Estado:** convertido. **Lido por:** 32 arquivos gerados; ver a visão geral.

- `estagio` → `stages.json` › `policy_graph.nodes[].id`
- `estagio` → `stages.json` › `policy_graph.nodes[].stage_id`
- `estagio` → `stages.json` › `stages[].id`
- `duracao` → `stages.json` › `stages[].start_date`
- `duracao` → `stages.json` › `stages[].end_date`
- `numero_patamares` → `stages.json` › `stages[].blocks[].id`
- `numero_patamares` → `stages.json` › `stages[].blocks[].name`
- `duracao` → `stages.json` › `stages[].blocks[].hours`
- `duracao` → `stages.json` › `post_study_thermal_stages[].start_date`
- `duracao` → `stages.json` › `post_study_thermal_stages[].end_date`
- `duracao` → `stages.json` › `post_study_water_stages[].start_date`
- `duracao` → `stages.json` › `post_study_water_stages[].end_date`
- `duracao` → `boundary_conditions.json` › `hydros[].past_defluences[].start_date`
- `duracao` → `boundary_conditions.json` › `hydros[].past_defluences[].end_date`
- `duracao` → `boundary_conditions.json` › `thermals[].commitments[].end_date`
- `duracao` → `boundary_conditions.json` › `thermals[].post_study_bounds[].cost_per_mwh`
- `duracao` → `boundary_conditions.json` › `thermals[].post_study_bounds[].min_mw`
- `duracao` → `boundary_conditions.json` › `thermals[].post_study_bounds[].max_mw`
- `carga` → `system/buses.json` › `buses[].deficit_segments[].depth_mw`
- `duracao` → `system/buses.json` › `buses[].deficit_segments[].depth_mw`
- `duracao` → `system/thermals.json` › `thermals[].cost_per_mwh`
- `duracao` → `system/thermals.json` › `thermals[].generation.min_mw`
- `duracao` → `system/thermals.json` › `thermals[].generation.max_mw`
- `numero_patamares` → `constraints/generic_parameters.json` › `scalar_parameters[].block_values[][]`
- `numero_patamares` → `constraints/line_bounds.parquet` › `block_id`
- `numero_patamares` → `constraints/thermal_bounds.parquet` › `block_id`
- `duracao` → `constraints/thermal_bounds.parquet` › `min_generation_mw`
- `duracao` → `constraints/thermal_bounds.parquet` › `max_generation_mw`
- `duracao` → `constraints/thermal_bounds.parquet` › `cost_per_mwh`
- `numero_patamares` → `constraints/pumping_bounds.parquet` › `block_id`
- `estagio` → `constraints/penalty_overrides_bus_deficit.parquet` › `stage_id`
- `numero_patamares` → `constraints/penalty_overrides_bus_deficit.parquet` › `block_id`
- `carga` → `constraints/penalty_overrides_bus_deficit.parquet` › `depth_mw`
- `duracao` → `system/energy_contracts.json` › `contracts[].price_per_mwh`
- `duracao` → `system/energy_contracts.json` › `contracts[].limits.min_mw`
- `duracao` → `system/energy_contracts.json` › `contracts[].limits.max_mw`
- `numero_patamares` → `constraints/contract_bounds.parquet` › `block_id`
- `duracao` → `constraints/contract_bounds.parquet` › `min_mw`
- `duracao` → `constraints/contract_bounds.parquet` › `max_mw`
- `duracao` → `constraints/contract_bounds.parquet` › `price_per_mwh`
- `duracao` → `system/hydros.json` › `hydros[].operational_start_date`
- `duracao` → `system/hydros.json` › `hydros[].entry_stage_id`
- `duracao_patamar` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `duracao_patamar` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `duracao` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `duracao_patamar` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `duracao` → `system/hydro_geometry.parquet` › `volume_hm3`
- `estagio` → `constraints/hydro_bounds.parquet` › `stage_id`
- `numero_patamares` → `constraints/hydro_bounds.parquet` › `block_id`
- `estagio` → `constraints/hydro_unit_group_bounds.parquet` › `stage_id`
- `numero_patamares` → `constraints/hydro_unit_group_bounds.parquet` › `block_id`
- `duracao_patamar` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `estagio` → `scenarios/inflow_seasonal_stats.parquet` › `stage_id`
- `estagio` → `scenarios/load_seasonal_stats.parquet` › `stage_id`
- `carga` → `scenarios/load_seasonal_stats.parquet` › `mean_mw`
- `duracao` → `scenarios/load_seasonal_stats.parquet` › `mean_mw`
- `estagio` → `scenarios/load_factors.json` › `load_factors[].stage_id`
- `numero_patamares` → `scenarios/load_factors.json` › `load_factors[].block_factors[].block_id`
- `carga` → `scenarios/load_factors.json` › `load_factors[].block_factors[].factor`
- `duracao` → `scenarios/load_factors.json` › `load_factors[].block_factors[].factor`
- `estagio` → `scenarios/non_controllable_stats.parquet` › `stage_id`
- `duracao` → `scenarios/non_controllable_stats.parquet` › `mean`
- `estagio` → `scenarios/non_controllable_factors.json` › `non_controllable_factors[].stage_id`
- `numero_patamares` → `scenarios/non_controllable_factors.json` › `non_controllable_factors[].block_factors[].block_id`
- `duracao` → `scenarios/non_controllable_factors.json` › `non_controllable_factors[].block_factors[].factor`
- `estagio` → `scenarios/external_ncs_scenarios.parquet` › `stage_id`
- `duracao` → `scenarios/external_ncs_scenarios.parquet` › `availability_factor`
- `estagio` → `scenarios/external_load_scenarios.parquet` › `stage_id`
- `carga` → `scenarios/external_load_scenarios.parquet` › `value_mw`
- `duracao` → `scenarios/external_load_scenarios.parquet` › `value_mw`
- `numero_patamares` → `constraints/generic_constraint_bounds.parquet` › `block_id`

### `dadger.rvN` › `DT`

**Estado:** convertido. **Lido por:** 30 arquivos gerados; ver a visão geral.

- `dia, mes, ano` → `stages.json` › `stages[].start_date`
- `dia, mes, ano` → `stages.json` › `stages[].end_date`
- `dia, mes, ano` → `stages.json` › `stages[].season_id`
- `dia, mes, ano` → `stages.json` › `post_study_thermal_stages[].start_date`
- `dia, mes, ano` → `stages.json` › `post_study_water_stages[].start_date`
- `dia, mes, ano` → `stages.json` › `post_study_water_stages[].end_date`
- `dia, mes, ano` → `boundary_conditions.json` › `hydros[].past_defluences[].start_date`
- `dia, mes, ano` → `boundary_conditions.json` › `hydros[].past_defluences[].end_date`
- `dia, mes, ano` → `boundary_conditions.json` › `hydros[].recent_inflows[].start_date`
- `dia, mes, ano` → `boundary_conditions.json` › `hydros[].recent_inflows[].end_date`
- `dia, mes, ano` → `boundary_conditions.json` › `thermals[].commitments[].start_date`
- `dia, mes, ano` → `system/buses.json` › `buses[].operational_start_date`
- `dia, mes, ano` → `system/lines.json` › `lines[].operational_start_date`
- `dia, mes, ano` → `system/thermals.json` › `thermals[].operational_start_date`
- `dia, mes, ano` → `system/thermals.json` › `thermals[].anticipated_config.lead_time_hours`
- `dia, mes, ano` → `system/pumping_stations.json` › `pumping_stations[].operational_start_date`
- `dia, mes, ano` → `system/non_controllable_sources.json` › `non_controllable_sources[].operational_start_date`
- `dia, mes, ano` → `system/energy_contracts.json` › `contracts[].operational_start_date`
- `dia` → `system/hydros.json` › `hydros[].operational_start_date`
- `mes` → `system/hydros.json` › `hydros[].operational_start_date`
- `ano` → `system/hydros.json` › `hydros[].operational_start_date`
- `dia, mes, ano` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `dia, mes, ano` → `system/hydro_geometry.parquet` › `volume_hm3`

### `dadger.rvN` › `EA`

**Estado:** não lido.

- todo o registro — *não lido.* ENA dos meses anteriores ao estudo, por REE, para a tendência hidrológica do DECOMP. Não lido: a árvore de cenários vem pronta de `vazoes.rvN` e o estado de afluências passadas da FCF de fronteira é derivado das observações de `vazoes.rvN`.

### `dadger.rvN` › `ES`

**Estado:** não lido.

- todo o registro — *não lido.* ENA das semanas anteriores ao estudo, por REE. Não lido, pelo mesmo motivo de `EA`.

### `dadger.rvN` › `EV`

**Estado:** convertido. **Lido por:** `system/hydros.json`.

- `modelo` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `volume_referencia` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`

### `dadger.rvN` › `EZ`

**Estado:** convertido. **Lido por:** `constraints/generic_constraints.json`, `constraints/generic_parameters.json`.

- `codigo_usina` → `constraints/generic_parameters.json` › `scalar_parameters[].expression`
- `volume` → `constraints/generic_parameters.json` › `scalar_parameters[].expression`
- `codigo_usina` → `constraints/generic_constraints.json` › `constraints[].expression`
- `volume` → `constraints/generic_constraints.json` › `constraints[].expression`

### `dadger.rvN` › `FA`

**Estado:** não lido.

- todo o registro — *arquivo de índice, lido para localizar os demais.* Nome do arquivo índice CSV das LIBs. Lido para localizar o índice; sem `FA`, nenhum arquivo LIBs é lido.

### `dadger.rvN` › `FC`

**Estado:** lido, não convertido. **Lido por:** `boundary/`, `stages.json`.

### `dadger.rvN` › `FD`

**Estado:** convertido. **Lido por:** `constraints/generic_constraints.json`, `constraints/hydro_bounds.parquet`, `constraints/hydro_unit_group_bounds.parquet`, `system/hydro_production_models.json`, `system/hydros.json`.

- `fator` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `frequencia` → `system/hydros.json` › `hydros[].unit_groups[].id`
- `fator` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- → `system/hydro_production_models.json` › `production_models[].stage_ranges[].start_stage_id`
- → `system/hydro_production_models.json` › `production_models[].stage_ranges[].end_stage_id`
- `fator` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `fator` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `fator` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `frequencia` → `constraints/hydro_unit_group_bounds.parquet` › `hydro_unit_group_id`
- `fator` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `codigo_usina` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`
- `fator` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`

### `dadger.rvN` › `FE`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/generic_parameters.json`.

- `coeficiente` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `estagio` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `numero_contrato` → `constraints/generic_constraints.json` › `constraints[].expression`
- `codigo_submercado` → `constraints/generic_constraints.json` › `constraints[].expression`
- `coeficiente` → `constraints/generic_constraints.json` › `constraints[].expression`
- `estagio` → `constraints/generic_constraints.json` › `constraints[].expression`

### `dadger.rvN` › `FI`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/generic_parameters.json`, `constraints/hydro_bounds.parquet`, `constraints/thermal_bounds.parquet`.

- `coeficiente` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `estagio` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `codigo_submercado_de` → `constraints/generic_constraints.json` › `constraints[].expression`
- `codigo_submercado_para` → `constraints/generic_constraints.json` › `constraints[].expression`
- `coeficiente` → `constraints/generic_constraints.json` › `constraints[].expression`
- `estagio` → `constraints/generic_constraints.json` › `constraints[].expression`

### `dadger.rvN` › `FJ`

**Estado:** não lido.

- todo o registro — *arquivo de índice, lido para localizar os demais.* Nome do arquivo de polinômios de jusante. Lido para localizar o arquivo, sozinho ou junto da chave `HIDRELETRICA-CADASTRO-RESERVATORIO-CURVAJUSANTE` do índice; se os dois apontam arquivos diferentes, é erro.

### `dadger.rvN` › `FP`

**Estado:** convertido em parte. **Lido por:** `system/hydro_production_models.json`.

- `tipo_entrada_janela_volume` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `limite_inferior_janela_volume` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `limite_superior_janela_volume` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `tipo_entrada_janela_volume` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `limite_inferior_janela_volume` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `limite_superior_janela_volume` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `janela de turbinamento, número de pontos de discretização` — *não lido.* Não convertidos: o Novomodelo ajusta cada usina de zero ao seu turbinamento máximo, com a sua própria discretização. O diagnóstico `decomp-fp-fit-fields-unconverted` lista os registros que fogem dos valores padrão do DECOMP. A janela de volume é lida (ver `fitting_window`).
- `janela de geração hidráulica, tolerância` — *não lido.* Campos 12 a 14 do `FP`. Não lidos: sem contrapartida no ajuste da FPHA do Novomodelo.

### `dadger.rvN` › `FT`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/generic_parameters.json`, `constraints/hydro_bounds.parquet`, `constraints/thermal_bounds.parquet`.

- `coeficiente` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `estagio` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `coeficiente` → `constraints/thermal_bounds.parquet` › `min_generation_mw`
- `coeficiente` → `constraints/thermal_bounds.parquet` › `max_generation_mw`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `min_generation_mw`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `codigo_usina` → `constraints/generic_constraints.json` › `constraints[].expression`
- `coeficiente` → `constraints/generic_constraints.json` › `constraints[].expression`
- `estagio` → `constraints/generic_constraints.json` › `constraints[].expression`
- `coeficiente` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `coeficiente` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`

### `dadger.rvN` › `FU`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/generic_parameters.json`, `constraints/hydro_bounds.parquet`, `constraints/hydro_unit_group_bounds.parquet`, `constraints/thermal_bounds.parquet`.

- `coeficiente` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `estagio` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `min_generation_mw`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `min_generation_mw`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `coeficiente` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `frequencia` → `constraints/hydro_unit_group_bounds.parquet` › `min_generation_mw`
- `codigo_usina` → `constraints/generic_constraints.json` › `constraints[].expression`
- `coeficiente` → `constraints/generic_constraints.json` › `constraints[].expression`
- `estagio` → `constraints/generic_constraints.json` › `constraints[].expression`

### `dadger.rvN` › `GP`

**Estado:** convertido. **Lido por:** `config.json`.

- `gap` → `config.json` › `training.stopping_rules[].relative_tolerance`

### `dadger.rvN` › `HA`

**Estado:** lido, não convertido.

- todo o registro — *adiado.* Declaração da família de restrições de afluência `HA`/`LA`/`CA` (declaração, limites e coeficientes). Lida pelos leitores do idecomp, sem conversão; diagnóstico `decomp-rha-family-unconverted`, que lista os códigos das restrições. Cada RHA limita a afluência total da usina (incremental mais a defluência de montante e a água em trânsito) na média do estágio, ponderada pelas horas dos patamares, e não em cada patamar; as restrições genéricas do Novomodelo ainda não têm uma variável de afluência no nível do estágio.

### `dadger.rvN` › `HE`

**Estado:** convertido em parte. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/generic_parameters.json`.

- `tipo_limite` → `constraints/generic_parameters.json` › `scalar_parameters[].kind`
- `tipo_limite` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `limite` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].id`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].name`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].description`
- `valor_penalidade` → `constraints/generic_constraints.json` › `constraints[].slack.penalty`
- `tipo_penalidade` → `constraints/generic_constraints.json` › `constraints[].slack.penalty`
- `codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `estagio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `limite` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `tipo_limite` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `forma_calculo_produtibilidades` — *não lido.* Forma de cálculo das produtibilidades da restrição de energia armazenada. Capturada pelo censo de restrições, mas nenhum emissor a consome: a energia é expandida com a produtibilidade acumulada calculada pelo conversor.
- `tipo_valores_produtibilidades` — *não lido.* Tipo dos valores de produtibilidade; capturado e não consumido, como `forma_calculo_produtibilidades`.
- `arquivo_produtibilidades` — *não lido.* Arquivo externo de produtibilidades da restrição; capturado e não consumido, e o arquivo nunca é aberto.

### `dadger.rvN` › `HQ`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/hydro_bounds.parquet`, `constraints/pumping_bounds.parquet`, `system/hydros.json`.

- `estagio_inicial, estagio_final` → `constraints/pumping_bounds.parquet` › `stage_id`
- `codigo_restricao` → `system/hydros.json` › `hydros[].diversion.downstream_id`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `max_outflow_m3s`
- `estagio_inicial` → `constraints/hydro_bounds.parquet` › `max_outflow_m3s`
- `estagio_final` → `constraints/hydro_bounds.parquet` › `max_outflow_m3s`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `min_turbined_m3s`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `min_diversion_m3s`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `max_diversion_m3s`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `min_spillage_m3s`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `max_spillage_m3s`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].id`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].name`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].description`
- `codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `estagio_inicial` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `estagio_final` → `constraints/generic_constraint_bounds.parquet` › `stage_id`

### `dadger.rvN` › `HV`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/hydro_bounds.parquet`.

- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `estagio_inicial` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `estagio_final` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].id`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].name`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].description`
- `codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `estagio_inicial` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `estagio_final` → `constraints/generic_constraint_bounds.parquet` › `stage_id`

### `dadger.rvN` › `IA`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/line_bounds.parquet`, `system/lines.json`.

- `nome_submercado_de, nome_submercado_para` → `system/lines.json` › `lines[].id`
- `nome_submercado_de, nome_submercado_para` → `system/lines.json` › `lines[].name`
- `nome_submercado_de` → `system/lines.json` › `lines[].source_bus_id`
- `nome_submercado_para` → `system/lines.json` › `lines[].target_bus_id`
- `limite_de_para` → `system/lines.json` › `lines[].capacity.direct_mw`
- `limite_para_de` → `system/lines.json` › `lines[].capacity.reverse_mw`
- `nome_submercado_de, nome_submercado_para` → `constraints/line_bounds.parquet` › `line_id`
- `estagio` → `constraints/line_bounds.parquet` › `stage_id`
- `limite_de_para` → `constraints/line_bounds.parquet` › `direct_mw`
- `limite_para_de` → `constraints/line_bounds.parquet` › `reverse_mw`
- `nome_submercado_de` → `constraints/generic_constraints.json` › `constraints[].expression`
- `nome_submercado_para` → `constraints/generic_constraints.json` › `constraints[].expression`

### `dadger.rvN` › `IR`

**Estado:** não lido.

- todo o registro — *não lido.* Opções de geração de relatórios de saída do DECOMP. Sem contrapartida no caso Novomodelo.

### `dadger.rvN` › `LA`

**Estado:** lido, não convertido.

- todo o registro — *adiado.* Limites por estágio da família `HA`/`LA`/`CA`; ver `HA`.

### `dadger.rvN` › `LQ`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/hydro_bounds.parquet`, `constraints/pumping_bounds.parquet`, `system/hydros.json`.

- `estagio` → `constraints/pumping_bounds.parquet` › `stage_id`
- `limite_inferior` → `constraints/pumping_bounds.parquet` › `min_m3s`
- `limite_superior` → `constraints/pumping_bounds.parquet` › `max_m3s`
- `limite_inferior` → `system/hydros.json` › `hydros[].diversion.downstream_id`
- `limite_superior` → `system/hydros.json` › `hydros[].diversion.downstream_id`
- `limite_inferior` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `limite_superior` → `constraints/hydro_bounds.parquet` › `max_outflow_m3s`
- `limite_inferior` → `constraints/hydro_bounds.parquet` › `min_turbined_m3s`
- `limite_superior` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `limite_inferior` → `constraints/hydro_bounds.parquet` › `min_diversion_m3s`
- `limite_superior` → `constraints/hydro_bounds.parquet` › `max_diversion_m3s`
- `limite_inferior` → `constraints/hydro_bounds.parquet` › `min_spillage_m3s`
- `limite_superior` → `constraints/hydro_bounds.parquet` › `max_spillage_m3s`
- `estagio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `limite_inferior` → `constraints/generic_constraint_bounds.parquet` › `block_id`
- `limite_inferior` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `limite_superior` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`

### `dadger.rvN` › `LU`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/hydro_bounds.parquet`, `constraints/hydro_unit_group_bounds.parquet`, `constraints/thermal_bounds.parquet`.

- `limite_inferior` → `constraints/thermal_bounds.parquet` › `min_generation_mw`
- `limite_superior` → `constraints/thermal_bounds.parquet` › `max_generation_mw`
- `limite_inferior` → `constraints/hydro_bounds.parquet` › `min_generation_mw`
- `limite_superior` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `limite_inferior` → `constraints/hydro_unit_group_bounds.parquet` › `min_generation_mw`
- `estagio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `limite_inferior` → `constraints/generic_constraint_bounds.parquet` › `block_id`
- `limite_inferior` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `limite_superior` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`

### `dadger.rvN` › `LV`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/hydro_bounds.parquet`.

- `limite_inferior` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `limite_superior` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `estagio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `limite_inferior` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `limite_superior` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`

### `dadger.rvN` › `MP`

**Estado:** convertido. **Lido por:** `constraints/generic_constraints.json`, `constraints/hydro_bounds.parquet`, `constraints/hydro_unit_group_bounds.parquet`, `system/hydro_production_models.json`, `system/hydros.json`.

- `manutencao` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `frequencia` → `system/hydros.json` › `hydros[].unit_groups[].id`
- `manutencao` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- → `system/hydro_production_models.json` › `production_models[].stage_ranges[].start_stage_id`
- → `system/hydro_production_models.json` › `production_models[].stage_ranges[].end_stage_id`
- `manutencao` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `manutencao` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `manutencao` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `frequencia` → `constraints/hydro_unit_group_bounds.parquet` › `hydro_unit_group_id`
- `manutencao` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `codigo_usina` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`
- `manutencao` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`

### `dadger.rvN` › `MT`

**Estado:** não lido.

- todo o registro — *não lido.* Manutenções programadas das UTEs (fator por estágio). Não lido: a disponibilidade térmica vem só de `CT`. Converter exige multiplicar `disponibilidade` pelo fator ao emitir `thermal_bounds.parquet`.

### `dadger.rvN` › `NI`

**Estado:** convertido em parte. **Lido por:** `config.json`.

- `iteracoes` → `config.json` › `training.stopping_rules[].limit`
- `tipo_limite` — *não lido.* Tipo do limite de iterações. Não lido: só `iteracoes` é usado no critério `iteration_limit`.

### `dadger.rvN` › `PD`

**Estado:** não lido.

- todo o registro — *não lido.* Escolha do algoritmo de solução do PL. Parâmetro do solver do DECOMP; sem contrapartida.

### `dadger.rvN` › `PE`

**Estado:** não lido.

- todo o registro — *não lido.* Alteração das penalidades de vertimento, intercâmbio e desvio por submercado. Não lido: `penalties.json` usa os valores padrão do conversor. Converter exige mapear cada `tipo` para o campo de penalidade correspondente. O campo do Novomodelo que o `tipo` 2 sobrepõe (custo de desvio ou folga de retirada de água) não está confirmado.

### `dadger.rvN` › `PQ`

**Estado:** convertido. **Lido por:** `constraints/generic_constraints.json`, `constraints/generic_parameters.json`, `scenarios/external_ncs_scenarios.parquet`, `scenarios/non_controllable_factors.json`, `scenarios/non_controllable_stats.parquet`, `system/non_controllable_sources.json`.

- `codigo_submercado, nome` → `system/non_controllable_sources.json` › `non_controllable_sources[].id`
- `nome, codigo_submercado` → `system/non_controllable_sources.json` › `non_controllable_sources[].name`
- `codigo_submercado` → `system/non_controllable_sources.json` › `non_controllable_sources[].bus_id`
- `geracao` → `system/non_controllable_sources.json` › `non_controllable_sources[].max_generation_mw`
- `nome` → `constraints/generic_parameters.json` › `scalar_parameters[].name`
- `geracao_k` → `constraints/generic_parameters.json` › `scalar_parameters[].block_values[][]`
- `codigo_submercado` → `scenarios/non_controllable_stats.parquet` › `ncs_id`
- `nome` → `scenarios/non_controllable_stats.parquet` › `ncs_id`
- `geracao` → `scenarios/non_controllable_stats.parquet` › `mean`
- `estagio` → `scenarios/non_controllable_stats.parquet` › `mean`
- `codigo_submercado` → `scenarios/non_controllable_factors.json` › `non_controllable_factors[].ncs_id`
- `nome` → `scenarios/non_controllable_factors.json` › `non_controllable_factors[].ncs_id`
- `geracao` → `scenarios/non_controllable_factors.json` › `non_controllable_factors[].block_factors[].factor`
- `codigo_submercado` → `scenarios/external_ncs_scenarios.parquet` › `ncs_id`
- `nome` → `scenarios/external_ncs_scenarios.parquet` › `ncs_id`
- `geracao` → `scenarios/external_ncs_scenarios.parquet` › `availability_factor`

### `dadger.rvN` › `PU`

**Estado:** não lido.

- todo o registro — *não lido.* Habilita a solução do problema via PL único. Sem contrapartida.

### `dadger.rvN` › `PV`

**Estado:** não lido.

- todo o registro — *não lido.* Penalidades das variáveis de folga e tolerâncias de viabilidade das restrições. Parâmetros internos do solver do DECOMP; sem contrapartida.

### `dadger.rvN` › `QI`

**Estado:** não lido.

- todo o registro — *não lido.* Tempo de viagem por usina usado no cálculo da ENA. Não lido: só afeta a agregação em energia, que o Novomodelo não faz.

### `dadger.rvN` › `RC`

**Estado:** não lido.

- todo o registro — *não lido.* Inclusão de restrições do tipo escada por mnemônico. Não lido.

### `dadger.rvN` › `RE`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/hydro_bounds.parquet`, `constraints/hydro_unit_group_bounds.parquet`, `constraints/thermal_bounds.parquet`.

- `estagio_inicial, estagio_final` → `constraints/thermal_bounds.parquet` › `stage_id`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `min_generation_mw`
- `estagio_inicial` → `constraints/hydro_bounds.parquet` › `min_generation_mw`
- `estagio_final` → `constraints/hydro_bounds.parquet` › `min_generation_mw`
- `codigo_restricao` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `estagio_inicial` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `estagio_final` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].id`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].name`
- `codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].description`
- `codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `estagio_inicial` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `estagio_final` → `constraints/generic_constraint_bounds.parquet` › `stage_id`

### `dadger.rvN` › `RI`

**Estado:** convertido. **Lido por:** 9 arquivos gerados; ver a visão geral.

- `geracao_maxima_60_hz` → `system/lines.json` › `lines[].capacity.direct_mw`
- `geracao_maxima_60_hz` → `system/lines.json` › `lines[].capacity.reverse_mw`
- `carga_ande` → `constraints/generic_parameters.json` › `scalar_parameters[].block_values[][]`
- `geracao_maxima_60_hz` → `constraints/line_bounds.parquet` › `direct_mw`
- `geracao_maxima_60_hz` → `constraints/line_bounds.parquet` › `reverse_mw`
- `estagio` → `constraints/hydro_unit_group_bounds.parquet` › `min_generation_mw`
- `geracao_minima_50_hz` → `constraints/hydro_unit_group_bounds.parquet` › `min_generation_mw`
- `geracao_minima_60_hz` → `constraints/hydro_unit_group_bounds.parquet` › `min_generation_mw`
- `geracao_maxima_50_hz` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`
- `geracao_maxima_60_hz` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`
- `carga_ande` → `scenarios/load_seasonal_stats.parquet` › `mean_mw`
- `carga_ande` → `scenarios/load_factors.json` › `load_factors[].block_factors[].factor`
- `carga_ande` → `scenarios/external_load_scenarios.parquet` › `value_mw`
- `carga_ande` → `constraints/generic_constraints.json` › `constraints[].id`
- `carga_ande` → `constraints/generic_constraints.json` › `constraints[].name`
- `carga_ande` → `constraints/generic_constraints.json` › `constraints[].description`
- `carga_ande` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `carga_ande` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `carga_ande` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `carga_ande` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`

### `dadger.rvN` › `RQ`

**Estado:** convertido. **Lido por:** `constraints/hydro_bounds.parquet`.

- `codigo_ree` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `vazao` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`

### `dadger.rvN` › `RT`

**Estado:** lido, não convertido.

- todo o registro — *adiado.* Retirada das restrições de soleira de vertedouro e de canal de desvio. Lido só pelo aviso `decomp-spill-sill-not-modeled`: `CRISTA` tira dele as linhas de vertedouro e `DESVIO` as de desvio, para todas as usinas do deck. Não há limite a suprimir no caso, porque a soleira não é modelada.

### `dadger.rvN` › `SB`

**Estado:** convertido. **Lido por:** 31 arquivos gerados; ver a visão geral.

- `codigo_submercado` → `system/buses.json` › `buses[].id`
- `nome_submercado` → `system/buses.json` › `buses[].name`
- `codigo_submercado` → `system/lines.json` › `lines[].exchange_cost`
- `nome_submercado` → `constraints/generic_parameters.json` › `scalar_parameters[].name`
- `codigo_submercado` → `system/hydros.json` › `hydros[].unit_groups[].bus_id`
- `codigo_submercado` → `scenarios/load_seasonal_stats.parquet` › `bus_id`
- `codigo_submercado` → `scenarios/load_factors.json` › `load_factors[].bus_id`
- `codigo_submercado` → `scenarios/external_load_scenarios.parquet` › `bus_id`

### `dadger.rvN` › `TE`

**Estado:** não lido.

- todo o registro — *não lido.* Título do estudo. Não lido.

### `dadger.rvN` › `TI`

**Estado:** convertido. **Lido por:** `constraints/hydro_bounds.parquet`.

- `codigo_usina` → `constraints/hydro_bounds.parquet` › `water_withdrawal_m3s`
- `taxa` → `constraints/hydro_bounds.parquet` › `water_withdrawal_m3s`

### `dadger.rvN` › `TS`

**Estado:** não lido.

- todo o registro — *não lido.* Tolerâncias do solver do DECOMP. Sem contrapartida.

### `dadger.rvN` › `TX`

**Estado:** convertido. **Lido por:** `stages.json`.

- `taxa` → `stages.json` › `policy_graph.annual_discount_rate`

### `dadger.rvN` › `UE`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/pumping_bounds.parquet`, `system/pumping_stations.json`.

- `codigo_usina` → `system/pumping_stations.json` › `pumping_stations[].id`
- `nome_usina` → `system/pumping_stations.json` › `pumping_stations[].name`
- `codigo_submercado` → `system/pumping_stations.json` › `pumping_stations[].bus_id`
- `codigo_usina_jusante` → `system/pumping_stations.json` › `pumping_stations[].source_hydro_id`
- `codigo_usina_montante` → `system/pumping_stations.json` › `pumping_stations[].destination_hydro_id`
- `taxa_consumo` → `system/pumping_stations.json` › `pumping_stations[].consumption_mw_per_m3s`
- `vazao_minima_bombeavel` → `system/pumping_stations.json` › `pumping_stations[].flow.min_m3s`
- `vazao_maxima_bombeavel` → `system/pumping_stations.json` › `pumping_stations[].flow.max_m3s`
- `codigo_usina` → `constraints/pumping_bounds.parquet` › `pumping_station_id`
- `codigo_usina` → `constraints/generic_constraints.json` › `constraints[].expression`

### `dadger.rvN` › `UH`

**Estado:** convertido em parte. **Lido por:** 31 arquivos gerados; ver a visão geral.

- `volume_inicial` → `penalties.json` › `hydro.storage_violation_below_cost`
- `volume_inicial` → `penalties.json` › `hydro.filling_target_violation_cost`
- `volume_inicial` → `penalties.json` › `hydro.turbined_violation_below_cost`
- `volume_inicial` → `penalties.json` › `hydro.outflow_violation_below_cost`
- `volume_inicial` → `penalties.json` › `hydro.outflow_violation_above_cost`
- `volume_inicial` → `penalties.json` › `hydro.evaporation_violation_cost`
- `volume_inicial` → `penalties.json` › `hydro.water_withdrawal_violation_cost`
- `volume_inicial` → `penalties.json` › `hydro.inflow_nonnegativity_cost`
- `codigo_usina` → `boundary_conditions.json` › `hydros[].hydro_id`
- `volume_inicial` → `boundary_conditions.json` › `hydros[].storage_hm3`
- `volume_morto_inicial` → `boundary_conditions.json` › `hydros[].storage_hm3`
- `estagio_inicio_producao` → `boundary_conditions.json` › `hydros[].storage_hm3`
- `configuracao_newave` → `boundary_conditions.json` › `hydros[].storage_hm3`
- `codigo_usina` → `constraints/generic_parameters.json` › `scalar_parameters[].name`
- `codigo_usina` → `constraints/generic_parameters.json` › `scalar_parameters[].computed_spec.hydro_id`
- `codigo_ree` → `constraints/generic_parameters.json` › `scalar_parameters[].expression`
- `codigo_usina` → `system/hydros.json` › `hydros[].id`
- `volume_inicial` → `system/hydros.json` › `hydros[].id`
- `configuracao_newave` → `system/hydros.json` › `hydros[].id`
- `configuracao_newave` → `system/hydros.json` › `hydros[].operational_start_date`
- `volume_morto_inicial` → `system/hydros.json` › `hydros[].operational_start_date`
- `estagio_inicio_producao` → `system/hydros.json` › `hydros[].operational_start_date`
- `configuracao_newave` → `system/hydros.json` › `hydros[].entry_stage_id`
- `volume_morto_inicial` → `system/hydros.json` › `hydros[].entry_stage_id`
- `estagio_inicio_producao` → `system/hydros.json` › `hydros[].entry_stage_id`
- `codigo_usina` → `system/hydros.json` › `hydros[].downstream_id`
- `vazao_defluente_minima` → `system/hydros.json` › `hydros[].outflow.min_outflow_m3s`
- `limite_superior_vertimento` → `system/hydros.json` › `hydros[].spillage.max_spillage_m3s`
- `volume_inicial` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `volume_inicial` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `evaporacao` → `system/hydros.json` › `hydros[].evaporation.coefficients_mm[]`
- `volume_inicial` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `volume_morto_inicial` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `codigo_usina` → `system/hydro_production_models.json` › `production_models[].hydro_id`
- `volume_inicial` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `volume_inicial` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `volume_inicial` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `volume_inicial` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].reference_volume.volume_hm3`
- `volume_morto_inicial` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].reference_volume.volume_hm3`
- `codigo_usina` → `system/hydro_geometry.parquet` › `hydro_id`
- `codigo_usina` → `system/hydro_energy_productivity.parquet` › `hydro_id`
- `volume_inicial` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `codigo_usina` → `system/tailrace_curves.parquet` › `hydro_id`
- `codigo_usina` → `constraints/hydro_bounds.parquet` › `hydro_id`
- `vazao_defluente_minima` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `codigo_ree` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `limite_superior_vertimento` → `constraints/hydro_bounds.parquet` › `max_spillage_m3s`
- `estagio_inicio_producao` → `constraints/hydro_bounds.parquet` › `filling_min_rate_m3s`
- `codigo_usina` → `constraints/hydro_unit_group_bounds.parquet` › `hydro_id`
- `volume_inicial` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `codigo_usina` → `scenarios/inflow_seasonal_stats.parquet` › `hydro_id`
- `codigo_usina` → `scenarios/external_inflow_scenarios.parquet` › `hydro_id`
- `configuracao_newave` → `scenarios/external_inflow_scenarios.parquet` › `value_m3s`
- `codigo_ree` → `constraints/generic_constraints.json` › `constraints[].expression`
- `volume_inicial` → `constraints/generic_constraints.json` › `constraints[].slack.penalty`
- `balanco_hidrico_patamar` — *não lido.* Sinalizador de balanço hídrico por patamar. Não lido: o Novomodelo faz o balanço por estágio.

### `dadger.rvN` › `VA`

**Estado:** convertido. **Lido por:** `system/hydros.json`.

- `codigo_posto_influenciador` → `system/hydros.json` › `hydros[].tailrace_flow.incremental_inflow_influences[].hydro_id`
- `fator_impacto_incremental` → `system/hydros.json` › `hydros[].tailrace_flow.incremental_inflow_influences[].factor`

### `dadger.rvN` › `VE`

**Estado:** convertido. **Lido por:** `constraints/hydro_bounds.parquet`.

- `codigo_usina` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `volume` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`

### `dadger.rvN` › `VI`

**Estado:** convertido. **Lido por:** `boundary_conditions.json`, `stages.json`, `system/hydros.json`.

- `duracao` → `stages.json` › `post_study_water_stages[].end_date`
- `codigo_usina` → `boundary_conditions.json` › `hydros[].hydro_id`
- `duracao` → `boundary_conditions.json` › `hydros[].past_defluences[].start_date`
- `duracao` → `boundary_conditions.json` › `hydros[].past_defluences[].end_date`
- `vazao_1..vazao_5` → `boundary_conditions.json` › `hydros[].past_defluences[].value_m3s`
- `duracao` → `system/hydros.json` › `hydros[].travel_time_hours`

### `dadger.rvN` › `VL`

**Estado:** convertido. **Lido por:** `system/hydros.json`.

- `coeficiente_a0 … coeficiente_a4` → `system/hydros.json` › `hydros[].tailrace.coefficients[]`
- `fator_impacto_defluencia` → `system/hydros.json` › `hydros[].tailrace_flow.own_outflow_factor`

### `dadger.rvN` › `VM`

**Estado:** convertido. **Lido por:** `boundary/`, `boundary_conditions.json`, `constraints/hydro_bounds.parquet`, `system/hydros.json`.

- `codigo_usina` → `constraints/hydro_bounds.parquet` › `filling_min_rate_m3s`
- `taxa_enchimento` → `constraints/hydro_bounds.parquet` › `filling_min_rate_m3s`

### `dadger.rvN` › `VT`

**Estado:** não lido.

- todo o registro — *não lido.* Nome do arquivo de cenários de vento. Não lido: a geração eólica vem de `renovaveis`.

### `dadger.rvN` › `VU`

**Estado:** convertido. **Lido por:** `system/hydros.json`.

- `fator_impacto_defluencia` → `system/hydros.json` › `hydros[].tailrace_flow.own_outflow_factor`
- `codigo_usina_influenciadora` → `system/hydros.json` › `hydros[].tailrace_flow.outflow_influences[].hydro_id`
- `fator_impacto_defluencia` → `system/hydros.json` › `hydros[].tailrace_flow.outflow_influences[].factor`

### `vazoes.rvN`

**Estado:** convertido em parte. **Lido por:** 10 arquivos gerados; ver a visão geral.

Árvore de cenários de vazão gerada pelo GEVAZP. O conversor lê probabilidades, previsões, cenários gerados e observações, mais as colunas de acoplamento das usinas marcadas `NW`; as seções abaixo ficam de fora ou são lidas só em parte.

- `probabilidades · cenario` → `stages.json` › `policy_graph.nodes[].id`
- `probabilidades · cenario` → `stages.json` › `policy_graph.nodes[].scenario_id`
- `probabilidades · probabilidade (estagio terminal)` → `stages.json` › `policy_graph.transitions[].probability`
- `observacoes_mensais · mes` → `boundary_conditions.json` › `hydros[].recent_inflows[].start_date`
- `observacoes_semanais · semana` → `boundary_conditions.json` › `hydros[].recent_inflows[].start_date`
- `observacoes_mensais · mes` → `boundary_conditions.json` › `hydros[].recent_inflows[].end_date`
- `observacoes_semanais · semana` → `boundary_conditions.json` › `hydros[].recent_inflows[].end_date`
- `observacoes_mensais · coluna do posto` → `boundary_conditions.json` › `hydros[].recent_inflows[].value_m3s`
- `observacoes_semanais · coluna do posto` → `boundary_conditions.json` › `hydros[].recent_inflows[].value_m3s`
- `previsoes · coluna do posto` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `cenarios_gerados · coluna do posto` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `probabilidades · probabilidade (estagio terminal)` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `previsoes · coluna do posto` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `cenarios_gerados · coluna do posto` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `probabilidades · probabilidade (estagio terminal)` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `previsoes · coluna do posto` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `cenarios_gerados · coluna do posto` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `probabilidades · probabilidade (estagio terminal)` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `previsoes · coluna do posto` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `previsoes · coluna do posto` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `cenarios_gerados · coluna do posto` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `probabilidades · probabilidade (estagio terminal)` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `previsoes · estagio` → `scenarios/external_inflow_scenarios.parquet` › `stage_id`
- `cenarios_gerados · estagio` → `scenarios/external_inflow_scenarios.parquet` › `stage_id`
- `cenarios_gerados · cenario` → `scenarios/external_inflow_scenarios.parquet` › `scenario_id`
- `previsoes · coluna do posto` → `scenarios/external_inflow_scenarios.parquet` › `value_m3s`
- `cenarios_gerados · coluna do posto` → `scenarios/external_inflow_scenarios.parquet` › `value_m3s`
- `previsoes_com_postos_artificiais · coluna do posto` → `scenarios/external_inflow_scenarios.parquet` › `value_m3s`
- `cenarios_calculados_com_postos_artificiais · coluna do posto` → `scenarios/external_inflow_scenarios.parquet` › `value_m3s`
- `probabilidades · cenario` → `scenarios/external_ncs_scenarios.parquet` › `scenario_id`
- `probabilidades · cenario` → `scenarios/external_load_scenarios.parquet` › `scenario_id`
- `previsoes_com_postos_artificiais` — *adiado.* Previsões incluindo os postos artificiais de acoplamento. Lidas só para dividir a vazão de um grupo de usinas marcadas `NW` como o NEWAVE a divide (`value_m3s` de `scenarios/external_inflow_scenarios.parquet`, com o aviso `decomp-nw-inflow-split-fallback` quando a divisão não vale); as colunas dos demais postos não são convertidas.
- `cenarios_calculados_com_postos_artificiais` — *adiado.* Cenários gerados incluindo postos artificiais. Lidos para o mesmo fim, nos estágios mensais do tronco e no leque terminal, e, no leque terminal, para a vazão das usinas auxiliares de acoplamento (`value_m3s` de `scenarios/external_inflow_scenarios.parquet`).
- `numero_aberturas_estagios` — *não lido.* Número de aberturas por estágio. Não lido: a forma da árvore é deduzida dos próprios cenários e das probabilidades.

### `hidr.dat`

**Estado:** convertido em parte. **Lido por:** 18 arquivos gerados; ver a visão geral.

Cadastro binário das hidrelétricas, compartilhado com o NEWAVE. As colunas abaixo não são lidas pela via DECOMP.

- `produtibilidade_especifica` → `penalties.json` › `hydro.storage_violation_below_cost`
- `a0_volume_cota … a4_volume_cota` → `penalties.json` › `hydro.storage_violation_below_cost`
- `canal_fuga_medio` → `penalties.json` › `hydro.storage_violation_below_cost`
- `perdas, tipo_perda` → `penalties.json` › `hydro.storage_violation_below_cost`
- `produtibilidade_especifica` → `penalties.json` › `hydro.filling_target_violation_cost`
- `a0_volume_cota … a4_volume_cota` → `penalties.json` › `hydro.filling_target_violation_cost`
- `canal_fuga_medio` → `penalties.json` › `hydro.filling_target_violation_cost`
- `perdas, tipo_perda` → `penalties.json` › `hydro.filling_target_violation_cost`
- `produtibilidade_especifica` → `penalties.json` › `hydro.turbined_violation_below_cost`
- `a0_volume_cota … a4_volume_cota` → `penalties.json` › `hydro.turbined_violation_below_cost`
- `canal_fuga_medio` → `penalties.json` › `hydro.turbined_violation_below_cost`
- `perdas, tipo_perda` → `penalties.json` › `hydro.turbined_violation_below_cost`
- `produtibilidade_especifica` → `penalties.json` › `hydro.outflow_violation_below_cost`
- `a0_volume_cota … a4_volume_cota` → `penalties.json` › `hydro.outflow_violation_below_cost`
- `canal_fuga_medio` → `penalties.json` › `hydro.outflow_violation_below_cost`
- `perdas, tipo_perda` → `penalties.json` › `hydro.outflow_violation_below_cost`
- `produtibilidade_especifica` → `penalties.json` › `hydro.outflow_violation_above_cost`
- `a0_volume_cota … a4_volume_cota` → `penalties.json` › `hydro.outflow_violation_above_cost`
- `canal_fuga_medio` → `penalties.json` › `hydro.outflow_violation_above_cost`
- `perdas, tipo_perda` → `penalties.json` › `hydro.outflow_violation_above_cost`
- `produtibilidade_especifica` → `penalties.json` › `hydro.evaporation_violation_cost`
- `a0_volume_cota … a4_volume_cota` → `penalties.json` › `hydro.evaporation_violation_cost`
- `canal_fuga_medio` → `penalties.json` › `hydro.evaporation_violation_cost`
- `perdas, tipo_perda` → `penalties.json` › `hydro.evaporation_violation_cost`
- `produtibilidade_especifica` → `penalties.json` › `hydro.water_withdrawal_violation_cost`
- `a0_volume_cota … a4_volume_cota` → `penalties.json` › `hydro.water_withdrawal_violation_cost`
- `canal_fuga_medio` → `penalties.json` › `hydro.water_withdrawal_violation_cost`
- `perdas, tipo_perda` → `penalties.json` › `hydro.water_withdrawal_violation_cost`
- `produtibilidade_especifica` → `penalties.json` › `hydro.inflow_nonnegativity_cost`
- `a0_volume_cota … a4_volume_cota` → `penalties.json` › `hydro.inflow_nonnegativity_cost`
- `canal_fuga_medio` → `penalties.json` › `hydro.inflow_nonnegativity_cost`
- `perdas, tipo_perda` → `penalties.json` › `hydro.inflow_nonnegativity_cost`
- `volume_minimo, volume_maximo` → `boundary_conditions.json` › `hydros[].storage_hm3`
- `tipo_regulacao, volume_referencia` → `boundary_conditions.json` › `hydros[].storage_hm3`
- `posto` → `boundary_conditions.json` › `hydros[].recent_inflows[].value_m3s`
- `submercado (usina 66)` → `system/lines.json` › `lines[].target_bus_id`
- `produtibilidade_especifica` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `volume_minimo` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `volume_maximo` → `constraints/generic_parameters.json` › `scalar_parameters[].values[][]`
- `codigo_usina_jusante` → `constraints/generic_parameters.json` › `scalar_parameters[].expression`
- `nome_usina` → `system/hydros.json` › `hydros[].name`
- `codigo_usina_jusante` → `system/hydros.json` › `hydros[].downstream_id`
- `volume_minimo` → `system/hydros.json` › `hydros[].reservoir.min_storage_hm3`
- `tipo_regulacao` → `system/hydros.json` › `hydros[].reservoir.min_storage_hm3`
- `volume_referencia` → `system/hydros.json` › `hydros[].reservoir.min_storage_hm3`
- `a0_volume_cota..a4_volume_cota` → `system/hydros.json` › `hydros[].reservoir.min_storage_hm3`
- `volume_maximo` → `system/hydros.json` › `hydros[].reservoir.max_storage_hm3`
- `tipo_regulacao` → `system/hydros.json` › `hydros[].reservoir.max_storage_hm3`
- `volume_referencia` → `system/hydros.json` › `hydros[].reservoir.max_storage_hm3`
- `a0_volume_cota..a4_volume_cota` → `system/hydros.json` › `hydros[].reservoir.max_storage_hm3`
- `a0_volume_cota..a4_volume_cota` → `system/hydros.json` › `hydros[].generation.model`
- `produtibilidade_especifica` → `system/hydros.json` › `hydros[].generation.model`
- `numero_conjuntos_maquinas` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `maquinas_conjunto_1..5` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `vazao_nominal_conjunto_1..5` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `potencia_nominal_conjunto_1..5` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `queda_nominal_conjunto_1..5` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `tipo_turbina` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `a0_volume_cota..a4_volume_cota` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `volume_minimo` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `volume_maximo` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `produtibilidade_especifica` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `canal_fuga_medio` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `perdas` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `tipo_perda` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `tipo_regulacao` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `codigo_usina_jusante` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `numero_polinomios_jusante` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `referencia_jusante_k` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `a0_jusante_k..a4_jusante_k` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `posto` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `numero_conjuntos_maquinas` → `system/hydros.json` › `hydros[].generation.max_generation_mw`
- `maquinas_conjunto_1..5` → `system/hydros.json` › `hydros[].generation.max_generation_mw`
- `potencia_nominal_conjunto_1..5` → `system/hydros.json` › `hydros[].generation.max_generation_mw`
- `numero_conjuntos_maquinas` → `system/hydros.json` › `hydros[].unit_groups[].id`
- `nome_usina` → `system/hydros.json` › `hydros[].unit_groups[].name`
- `submercado` → `system/hydros.json` › `hydros[].unit_groups[].bus_id`
- `numero_conjuntos_maquinas` → `system/hydros.json` › `hydros[].unit_groups[].max_generation_mw`
- `maquinas_conjunto_1..5` → `system/hydros.json` › `hydros[].unit_groups[].max_generation_mw`
- `potencia_nominal_conjunto_1..5` → `system/hydros.json` › `hydros[].unit_groups[].max_generation_mw`
- `numero_conjuntos_maquinas` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `maquinas_conjunto_1..5` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `vazao_nominal_conjunto_1..5` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `potencia_nominal_conjunto_1..5` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `queda_nominal_conjunto_1..5` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `tipo_turbina` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `a0_volume_cota..a4_volume_cota` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `volume_minimo` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `volume_maximo` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `produtibilidade_especifica` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `canal_fuga_medio` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `perdas` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `tipo_perda` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `tipo_regulacao` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `codigo_usina_jusante` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `numero_polinomios_jusante` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `referencia_jusante_k` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `a0_jusante_k..a4_jusante_k` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `posto` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `produtibilidade_especifica` → `system/hydros.json` › `hydros[].specific_productivity_mw_per_m3s_per_m`
- `produtibilidade_especifica` → `system/hydros.json` › `hydros[].efficiency.value`
- `canal_fuga_medio` → `system/hydros.json` › `hydros[].tailrace.coefficients[]`
- `posto` → `system/hydros.json` › `hydros[].tailrace_flow.incremental_inflow_influences[].hydro_id`
- `tipo_perda` → `system/hydros.json` › `hydros[].hydraulic_losses.type`
- `perdas` → `system/hydros.json` › `hydros[].hydraulic_losses.type`
- `perdas` → `system/hydros.json` › `hydros[].hydraulic_losses.value`
- `tipo_perda` → `system/hydros.json` › `hydros[].hydraulic_losses.value`
- `perdas` → `system/hydros.json` › `hydros[].hydraulic_losses.value_m`
- `tipo_perda` → `system/hydros.json` › `hydros[].hydraulic_losses.value_m`
- `evaporacao_JAN..evaporacao_DEZ` → `system/hydros.json` › `hydros[].evaporation.coefficients_mm[]`
- `volume_minimo` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `volume_maximo` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `a0_volume_cota..a4_volume_cota` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `volume_referencia` → `system/hydros.json` › `hydros[].evaporation.reference_volumes_hm3[]`
- `desvio` → `system/hydros.json` › `hydros[].diversion.downstream_id`
- `desvio` → `system/hydros.json` › `hydros[].diversion.max_flow_m3s`
- `a0_volume_cota..a4_volume_cota` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].model`
- `produtibilidade_especifica` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].model`
- `volume_minimo` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `volume_maximo` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `tipo_regulacao` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `volume_referencia` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `a0_volume_cota..a4_volume_cota` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_min_hm3`
- `volume_minimo` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `volume_maximo` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `tipo_regulacao` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `volume_referencia` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `a0_volume_cota..a4_volume_cota` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.fitting_window.volume_max_hm3`
- `posto` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.spillage_fit_max_m3s`
- `numero_conjuntos_maquinas` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `maquinas_conjunto_1..5` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `vazao_nominal_conjunto_1..5` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `potencia_nominal_conjunto_1..5` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `queda_nominal_conjunto_1..5` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `tipo_turbina` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `a0_volume_cota..a4_volume_cota` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `volume_minimo` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `volume_maximo` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `produtibilidade_especifica` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `canal_fuga_medio` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `perdas` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `tipo_perda` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `tipo_regulacao` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `codigo_usina_jusante` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `numero_polinomios_jusante` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `referencia_jusante_k` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `a0_jusante_k..a4_jusante_k` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `posto` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `volume_minimo` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].reference_volume.volume_hm3`
- `volume_maximo` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].reference_volume.volume_hm3`
- `tipo_regulacao` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].reference_volume.volume_hm3`
- `volume_referencia` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].reference_volume.volume_hm3`
- `a0_volume_cota..a4_volume_cota` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].reference_volume.volume_hm3`
- `volume_minimo` → `system/hydro_geometry.parquet` › `volume_hm3`
- `volume_maximo` → `system/hydro_geometry.parquet` › `volume_hm3`
- `tipo_regulacao` → `system/hydro_geometry.parquet` › `volume_hm3`
- `volume_referencia` → `system/hydro_geometry.parquet` › `volume_hm3`
- `a0_volume_cota..a4_volume_cota` → `system/hydro_geometry.parquet` › `volume_hm3`
- `a0_volume_cota..a4_volume_cota` → `system/hydro_geometry.parquet` › `height_m`
- `a0_cota_area..a4_cota_area` → `system/hydro_geometry.parquet` › `area_km2`
- `produtibilidade_especifica` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `a0_volume_cota..a4_volume_cota` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `canal_fuga_medio` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `perdas` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `tipo_perda` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `volume_minimo` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `volume_maximo` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `tipo_regulacao` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `volume_referencia` → `system/hydro_energy_productivity.parquet` › `equivalent_productivity_mw_per_m3s`
- `produtibilidade_especifica` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `a0_volume_cota..a4_volume_cota` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `canal_fuga_medio` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `perdas` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `tipo_perda` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `volume_minimo` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `volume_maximo` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `tipo_regulacao` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `volume_referencia` → `system/hydro_energy_productivity.parquet` › `integrated_equivalent_productivity_mw_per_m3s`
- `vazao_minima_historica` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `tipo_regulacao` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `codigo_usina_jusante` → `constraints/hydro_bounds.parquet` › `min_outflow_m3s`
- `maquinas_conjunto_1..5` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `vazao_nominal_conjunto_1..5` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `potencia_nominal_conjunto_1..5` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `queda_nominal_conjunto_1..5` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `potencia_nominal_conjunto_1..5` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `volume_minimo` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `volume_maximo` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `tipo_regulacao` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `volume_referencia` → `constraints/hydro_bounds.parquet` › `min_storage_hm3`
- `volume_minimo` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `volume_maximo` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `tipo_regulacao` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `volume_referencia` → `constraints/hydro_bounds.parquet` › `max_storage_hm3`
- `desvio` → `constraints/hydro_bounds.parquet` › `min_diversion_m3s`
- `desvio` → `constraints/hydro_bounds.parquet` › `max_diversion_m3s`
- `numero_conjuntos_maquinas` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `maquinas_conjunto_1..5` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `vazao_nominal_conjunto_1..5` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `potencia_nominal_conjunto_1..5` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `queda_nominal_conjunto_1..5` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `tipo_turbina` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `a0_volume_cota..a4_volume_cota` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `volume_minimo` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `volume_maximo` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `produtibilidade_especifica` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `canal_fuga_medio` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `perdas` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `tipo_perda` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `tipo_regulacao` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `codigo_usina_jusante` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `numero_polinomios_jusante` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `referencia_jusante_k` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `a0_jusante_k..a4_jusante_k` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `posto` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `numero_conjuntos_maquinas` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`
- `maquinas_conjunto_1..5` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`
- `potencia_nominal_conjunto_1..5` → `constraints/hydro_unit_group_bounds.parquet` › `max_generation_mw`
- `posto` → `scenarios/external_inflow_scenarios.parquet` › `value_m3s`
- `submercado` → `scenarios/load_seasonal_stats.parquet` › `mean_mw`
- `submercado` → `scenarios/external_load_scenarios.parquet` › `value_mw`
- `codigo_usina_jusante` → `constraints/generic_constraints.json` › `constraints[].expression`
- `produtibilidade_especifica` → `constraints/generic_constraints.json` › `constraints[].slack.penalty`
- `a0_volume_cota … a4_volume_cota` → `constraints/generic_constraints.json` › `constraints[].slack.penalty`
- `canal_fuga_medio` → `constraints/generic_constraints.json` › `constraints[].slack.penalty`
- `perdas, tipo_perda` → `constraints/generic_constraints.json` › `constraints[].slack.penalty`
- `volume_minimo` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `volume_maximo` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `volume_minimo` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`
- `a0..a4_jusante_1..6, referencia_jusante_1..6, numero_polinomios_jusante` — *não lido.* Polinômios cota-vazão de jusante do cadastro. Não lidos: as curvas de jusante de `tailrace_curves.parquet` vêm de `polinjus`; sem `polinjus`, a usina fica com o `canal_fuga_medio` constante.
- `cota_minima, cota_maxima` — *não lido.* Cotas mínima e máxima do reservatório. Não lidas: a geometria usa o polinômio cota-volume avaliado nos volumes limites.
- `volume_vertedouro, volume_desvio` — *adiado.* Volumes de soleira do vertedouro e do canal de desvio. Lidos (com as alterações `AC VSVERT`/`VMDESV`) só pelo aviso `decomp-spill-sill-not-modeled`, que lista as usinas operadas cujo armazenamento inicial fica abaixo de uma soleira num estágio em que o armazenamento pode variar. A soleira não é modelada: o DECOMP a aplica fora do PL, entre iterações, e a regra exata é uma disjunção que exige variáveis inteiras.
- `fator_carga_maximo, fator_carga_minimo` — *não lido.* Fatores de carga máximo e mínimo. Não lidos; o Novomodelo não limita o fator de carga.
- `teif, ip` — *não lido.* Taxas de indisponibilidade forçada e programada. Não lidas na via DECOMP: a disponibilidade vem dos registros `MP` e `FD` do `dadger`.
- `numero_unidades_base, representacao_conjunto` — *não lido.* Número de unidades de base e forma de representação dos conjuntos. Não lidos: os grupos de unidades são derivados de `numero_conjuntos_maquinas` e das colunas por conjunto.
- `influencia_vertimento_canal_fuga` — *adiado.* Sinalizador de influência do vertimento no canal de fuga. Lido só pelo diagnóstico `fpha-spill-outside-tailrace`, que lista as usinas FPHA com sinalizador 0: nelas o DECOMP não ajusta coeficiente de vertimento, e o ajuste do Novomodelo sempre avalia as curvas de jusante sobre a defluência total.
- `empresa, observacao, data` — *não lido.* Metadados do cadastro (empresa, observação, data). Não lidos.

### `mlt.dat`

**Estado:** convertido. **Lido por:** `system/hydro_production_models.json`.

Médias de longo termo mensais das vazões naturais por posto, lidas só para a faixa de vertimento do ajuste da FPHA. Os termos de vazão defasada dos cortes de fronteira não as usam: o modelo de origem os avalia sobre a vazão do posto de acoplamento, sem descontar a média.

- → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.spillage_fit_max_m3s`

### `dadgnl.rvN` › `GL`

**Estado:** convertido em parte. **Lido por:** `boundary/`, `boundary_conditions.json`, `constraints/generic_constraint_bounds.parquet`, `constraints/hydro_bounds.parquet`, `constraints/thermal_bounds.parquet`, `stages.json`, `system/thermals.json`.

- `data_inicio` → `stages.json` › `post_study_thermal_stages[].start_date`
- `estagio, data_inicio` → `boundary_conditions.json` › `thermals[].commitments[].start_date`
- `data_inicio` → `boundary_conditions.json` › `thermals[].commitments[].end_date`
- `geracao` → `boundary_conditions.json` › `thermals[].commitments[].value_mw`
- `duracao` → `boundary_conditions.json` › `thermals[].commitments[].value_mw`
- `data_inicio` → `boundary_conditions.json` › `thermals[].post_study_bounds[].stage_id`
- `data_inicio` → `system/thermals.json` › `thermals[].anticipated_config.lead_time_hours`
- `geracao` → `constraints/thermal_bounds.parquet` › `min_generation_mw`
- `geracao` → `constraints/thermal_bounds.parquet` › `max_generation_mw`
- `geracao` → `constraints/hydro_bounds.parquet` › `min_generation_mw`
- `geracao` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `geracao` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `duracao` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `geracao` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`
- `duracao` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`
- `codigo_submercado` — *não lido.* Submercado repetido no registro de despacho comandado. Não lido: o submercado da térmica vem de `TG`.

### `dadgnl.rvN` › `GS`

**Estado:** convertido. **Lido por:** `boundary/`, `boundary_conditions.json`, `stages.json`, `system/thermals.json`.

- `mes, semanas` → `boundary_conditions.json` › `thermals[].commitments[].start_date`
- `mes, semanas` → `boundary_conditions.json` › `thermals[].post_study_bounds[].cost_per_mwh`
- `mes, semanas` → `system/thermals.json` › `thermals[].anticipated_config.lead_time_hours`

### `dadgnl.rvN` › `NL`

**Estado:** convertido em parte. **Lido por:** `boundary_conditions.json`, `stages.json`, `system/thermals.json`.

- `lag` → `system/thermals.json` › `thermals[].anticipated_config.lead_stages`
- `codigo_submercado` — *não lido.* Submercado repetido no registro de lag. Não lido: só `codigo_usina` e `lag` são usados.

### `dadgnl.rvN` › `TG`

**Estado:** convertido. **Lido por:** `boundary/`, `boundary_conditions.json`, `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/hydro_bounds.parquet`, `constraints/thermal_bounds.parquet`, `stages.json`, `system/thermals.json`.

- `codigo_usina` → `boundary_conditions.json` › `thermals`
- `codigo_usina` → `boundary_conditions.json` › `thermals[].thermal_id`
- `inflexibilidade, disponibilidade` → `boundary_conditions.json` › `thermals[].commitments[].value_mw`
- `cvu` → `boundary_conditions.json` › `thermals[].post_study_bounds[].cost_per_mwh`
- `inflexibilidade` → `boundary_conditions.json` › `thermals[].post_study_bounds[].min_mw`
- `disponibilidade` → `boundary_conditions.json` › `thermals[].post_study_bounds[].max_mw`
- `codigo_usina` → `system/thermals.json` › `thermals[].id`
- `nome` → `system/thermals.json` › `thermals[].name`
- `codigo_submercado` → `system/thermals.json` › `thermals[].bus_id`
- `cvu` → `system/thermals.json` › `thermals[].cost_per_mwh`
- `inflexibilidade` → `system/thermals.json` › `thermals[].generation.min_mw`
- `disponibilidade` → `system/thermals.json` › `thermals[].generation.max_mw`
- `inflexibilidade, disponibilidade` → `constraints/thermal_bounds.parquet` › `min_generation_mw`
- `inflexibilidade, disponibilidade` → `constraints/thermal_bounds.parquet` › `max_generation_mw`
- `inflexibilidade, disponibilidade` → `constraints/hydro_bounds.parquet` › `min_generation_mw`
- `inflexibilidade, disponibilidade` → `constraints/hydro_bounds.parquet` › `max_generation_mw`
- `inflexibilidade, disponibilidade` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `inflexibilidade, disponibilidade` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`

### `renovaveis*`

**Estado:** convertido em parte. **Lido por:** `constraints/generic_constraints.json`, `scenarios/external_ncs_scenarios.parquet`, `scenarios/non_controllable_factors.json`, `scenarios/non_controllable_stats.parquet`, `system/non_controllable_sources.json`.

Parques eólicos equivalentes (PEE) das LIBs. O conversor lê o cadastro, o submercado, o estado de operação (`PEE-CONFIG-PER`, que decide se o parque pode ter a geração cortada) e a geração por período e patamar, do card `PEE-GER-PER-PAT-CEN` (com cenários, reduzidos a um valor) ou do card determinístico `PEE-GER-PER-PAT`; um parque declarado nos dois é rejeitado. O `PerFin` dos dois cards não é lido: cada linha vale só para o seu `PerIni`.

- `PEE-GER-PER-PAT-CEN · codigo_pee` → `system/non_controllable_sources.json` › `non_controllable_sources[].id`
- `PEE-GER-PER-PAT · codigo_pee` → `system/non_controllable_sources.json` › `non_controllable_sources[].id`
- `PEE-CAD · nome_pee` → `system/non_controllable_sources.json` › `non_controllable_sources[].name`
- `PEE-SUBM · codigo_submercado` → `system/non_controllable_sources.json` › `non_controllable_sources[].name`
- `PEE-SUBM · codigo_submercado` → `system/non_controllable_sources.json` › `non_controllable_sources[].bus_id`
- `PEE-GER-PER-PAT-CEN · geracao` → `system/non_controllable_sources.json` › `non_controllable_sources[].max_generation_mw`
- `PEE-GER-PER-PAT · geracao` → `system/non_controllable_sources.json` › `non_controllable_sources[].max_generation_mw`
- `PEE-CONFIG-PER · estado_operacao` → `system/non_controllable_sources.json` › `non_controllable_sources[].allow_curtailment`
- `PEE-GER-PER-PAT-CEN · codigo_pee` → `scenarios/non_controllable_stats.parquet` › `ncs_id`
- `PEE-GER-PER-PAT · codigo_pee` → `scenarios/non_controllable_stats.parquet` › `ncs_id`
- `PEE-GER-PER-PAT-CEN · geracao` → `scenarios/non_controllable_stats.parquet` › `mean`
- `PEE-GER-PER-PAT · geracao` → `scenarios/non_controllable_stats.parquet` › `mean`
- `PEE-GER-PER-PAT-CEN · codigo_pee` → `scenarios/non_controllable_factors.json` › `non_controllable_factors[].ncs_id`
- `PEE-GER-PER-PAT · codigo_pee` → `scenarios/non_controllable_factors.json` › `non_controllable_factors[].ncs_id`
- `PEE-GER-PER-PAT-CEN · geracao` → `scenarios/non_controllable_factors.json` › `non_controllable_factors[].block_factors[].factor`
- `PEE-GER-PER-PAT · geracao` → `scenarios/non_controllable_factors.json` › `non_controllable_factors[].block_factors[].factor`
- `PEE-GER-PER-PAT-CEN · codigo_pee` → `scenarios/external_ncs_scenarios.parquet` › `ncs_id`
- `PEE-GER-PER-PAT · codigo_pee` → `scenarios/external_ncs_scenarios.parquet` › `ncs_id`
- `PEE-GER-PER-PAT-CEN · geracao` → `scenarios/external_ncs_scenarios.parquet` › `availability_factor`
- `PEE-GER-PER-PAT · geracao` → `scenarios/external_ncs_scenarios.parquet` › `availability_factor`
- `pee_pot_inst_per` — *não lido.* Potência instalada do parque por período. Não lida: a fonte não controlável do Novomodelo não carrega capacidade instalada.

### `polinjus.csv`

**Estado:** convertido em parte. **Lido por:** `constraints/hydro_bounds.parquet`, `constraints/hydro_unit_group_bounds.parquet`, `system/hydro_production_models.json`, `system/hydros.json`, `system/tailrace_curves.parquet`.

Famílias de curvas de jusante das LIBs. O conversor lê o cadastro das famílias e os segmentos polinomiais; os cards abaixo ficam de fora.

- `hidreletrica_curvajusante · nivel_montante_referencia` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · limite_superior_vazao_jusante` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0..coeficiente_a4` → `system/hydros.json` › `hydros[].generation.max_turbined_m3s`
- `hidreletrica_curvajusante · nivel_montante_referencia` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · limite_superior_vazao_jusante` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0..coeficiente_a4` → `system/hydros.json` › `hydros[].unit_groups[].max_turbined_m3s`
- `hidreletrica_curvajusante · nivel_montante_referencia` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · limite_superior_vazao_jusante` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0..coeficiente_a4` → `system/hydro_production_models.json` › `production_models[].stage_ranges[].fpha_config.turbined_fit_max_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · codigo_usina` → `system/tailrace_curves.parquet` › `hydro_id`
- `hidreletrica_curvajusante_polinomio_segmento · indice_familia` → `system/tailrace_curves.parquet` › `family_id`
- `hidreletrica_curvajusante · nivel_montante_referencia` → `system/tailrace_curves.parquet` › `downstream_reference_level_m`
- `hidreletrica_curvajusante_polinomio_segmento · indice_polinomio` → `system/tailrace_curves.parquet` › `segment_id`
- `hidreletrica_curvajusante_polinomio_segmento · limite_inferior_vazao_jusante` → `system/tailrace_curves.parquet` › `outflow_min_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · limite_superior_vazao_jusante` → `system/tailrace_curves.parquet` › `outflow_max_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0` → `system/tailrace_curves.parquet` › `coefficient_0`
- `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a1` → `system/tailrace_curves.parquet` › `coefficient_1`
- `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a2` → `system/tailrace_curves.parquet` › `coefficient_2`
- `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a3` → `system/tailrace_curves.parquet` › `coefficient_3`
- `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a4` → `system/tailrace_curves.parquet` › `coefficient_4`
- `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0..coeficiente_a4` → `constraints/hydro_bounds.parquet` › `max_turbined_m3s`
- `hidreletrica_curvajusante · nivel_montante_referencia` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · limite_superior_vazao_jusante` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `hidreletrica_curvajusante_polinomio_segmento · coeficiente_a0..coeficiente_a4` → `constraints/hydro_unit_group_bounds.parquet` › `max_turbined_m3s`
- `hidreletrica_curvajusante_polinomio` — *não lido.* Cabeçalho de polinômio por família. Não lido: os segmentos trazem os coeficientes diretamente.
- `hidreletrica_curvajusante_afogamentoexplicito_padrao` — *não lido.* Habilitação padrão do tratamento de afogamento explícito. Não lida: o Novomodelo escolhe a família pela defluência de jusante sem afogamento explícito.
- `hidreletrica_curvajusante_afogamentoexplicito_usina` — *não lido.* Habilitação do afogamento explícito por usina. Não lida; ver o card padrão.

### `lib_restricao-eletrica-especial*.csv`

**Estado:** convertido. **Lido por:** `constraints/generic_constraint_bounds.parquet`, `constraints/generic_constraints.json`, `constraints/generic_parameters.json`.

Restrições elétricas especiais das LIBs. O conversor lê os cards indexados por período e os de horizonte e de limites indexados por data; cada apelido de forma curta (`RE`, `RE-*`, `ALIAS-ELET*`) é lido como o card longo correspondente. A fórmula de uma restrição que varia por intervalo de estágios ou de datas e por patamar (`RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR`, `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR`) é lida como override de fórmula da restrição `FORMULA`, sem resolver a precedência entre overrides. Datas viram estágios do estágio que contém a data de início ao estágio que contém a data de fim, inclusive; data fora do calendário é erro, com o código da restrição ou do apelido e a data na mensagem, e um intervalo de estágios ou de datas que termina antes de começar também, com o card e o código na mensagem. Uma inequação pode vir do card `RESTRICAO-ELETRICA-INEQUACAO` (com ou sem variações por período) ou só das linhas `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR`; nesse caso a restrição vale apenas nos estágios e patamares que as linhas cobrem. Linhas por período ou por data que não se aplicam ao formato da restrição, como as de fórmula numa inequação, geram aviso. Números com expoente (`1E+31`) são aceitos nas fórmulas; um limite resultante com magnitude ≥ 1e21 vira nulo. Os nomes dos cards só são reconhecidos em maiúsculas, como o manual os escreve, e cada linha que não é um card conhecido é ignorada e listada no aviso `libs-unread-lines`.

- `ALIAS-ELETRICO · identificador_alias` → `constraints/generic_parameters.json` › `scalar_parameters[].name`
- `EXPRESSAO-ELETRICA · identificador_expressao` → `constraints/generic_parameters.json` › `scalar_parameters[].name`
- `EXPRESSAO-ELETRICA · formula` → `constraints/generic_parameters.json` › `scalar_parameters[].kind`
- `EXPRESSAO-ELETRICA · formula` → `constraints/generic_parameters.json` › `scalar_parameters[].expression`
- `ALIAS-ELETRICO-VALOR-PERIODO-PATAMAR · estagio_inicio` → `constraints/generic_parameters.json` › `scalar_parameters[].block_values[][]`
- `ALIAS-ELETRICO-VALOR-PERIODO-PATAMAR · estagio_fim` → `constraints/generic_parameters.json` › `scalar_parameters[].block_values[][]`
- `ALIAS-ELETRICO-VALOR-PERIODO-PATAMAR · patamar` → `constraints/generic_parameters.json` › `scalar_parameters[].block_values[][]`
- `ALIAS-ELETRICO-VALOR-PERIODO-PATAMAR · valor` → `constraints/generic_parameters.json` › `scalar_parameters[].block_values[][]`
- `RESTRICAO-ELETRICA-FORMULA · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].id`
- `RESTRICAO-ELETRICA-INEQUACAO · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].id`
- `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].id`
- `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].id`
- `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].id`
- `RESTRICAO-ELETRICA-FORMULA · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].name`
- `RESTRICAO-ELETRICA-INEQUACAO · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].name`
- `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].name`
- `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].name`
- `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].name`
- `RESTRICAO-ELETRICA-FORMULA · formula` → `constraints/generic_constraints.json` › `constraints[].expression`
- `RESTRICAO-ELETRICA-INEQUACAO · formula` → `constraints/generic_constraints.json` › `constraints[].expression`
- `RESTRICAO-ELETRICA-INEQUACAO · operador` → `constraints/generic_constraints.json` › `constraints[].expression`
- `RESTRICAO-ELETRICA-INEQUACAO · formula_limite` → `constraints/generic_constraints.json` › `constraints[].expression`
- `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · formula` → `constraints/generic_constraints.json` › `constraints[].expression`
- `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · operador` → `constraints/generic_constraints.json` › `constraints[].expression`
- `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · formula_limite` → `constraints/generic_constraints.json` › `constraints[].expression`
- `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · formula` → `constraints/generic_constraints.json` › `constraints[].expression`
- `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · formula` → `constraints/generic_constraints.json` › `constraints[].expression`
- `RESTRICAO-ELETRICA-HABILITA · codigo_restricao` → `constraints/generic_constraints.json` › `constraints[].active_when`
- `RESTRICAO-ELETRICA-HABILITA · codigo_regra_ativacao` → `constraints/generic_constraints.json` › `constraints[].active_when`
- `RESTRICAO-ELETRICA-REGRA-ATIVACAO · codigo_regra_ativacao` → `constraints/generic_constraints.json` › `constraints[].active_when`
- `RESTRICAO-ELETRICA-REGRA-ATIVACAO · regra_ativacao` → `constraints/generic_constraints.json` › `constraints[].active_when`
- `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO · tipo_violacao` → `constraints/generic_constraints.json` › `constraints[].slack.enabled`
- `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · tipo_violacao` → `constraints/generic_constraints.json` › `constraints[].slack.enabled`
- `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · estagio_inicio` → `constraints/generic_constraints.json` › `constraints[].slack.enabled`
- `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · estagio_fim` → `constraints/generic_constraints.json` › `constraints[].slack.enabled`
- `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO · custo_violacao` → `constraints/generic_constraints.json` › `constraints[].slack.penalty`
- `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · custo_violacao` → `constraints/generic_constraints.json` › `constraints[].slack.penalty`
- `EXPRESSAO-ELETRICA · identificador_expressao` → `constraints/generic_constraints.json` › `expressions[].name`
- `RESTRICAO-ELETRICA-FORMULA · codigo_restricao` → `constraints/generic_constraints.json` › `expressions[].name`
- `RESTRICAO-ELETRICA-INEQUACAO · codigo_restricao` → `constraints/generic_constraints.json` › `expressions[].name`
- `EXPRESSAO-ELETRICA · formula` → `constraints/generic_constraints.json` › `expressions[].expression`
- `RESTRICAO-ELETRICA-FORMULA · formula` → `constraints/generic_constraints.json` › `expressions[].expression`
- `RESTRICAO-ELETRICA-INEQUACAO · formula` → `constraints/generic_constraints.json` › `expressions[].expression`
- `RESTRICAO-ELETRICA-FORMULA · codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `RESTRICAO-ELETRICA-INEQUACAO · codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · codigo_restricao` → `constraints/generic_constraint_bounds.parquet` › `constraint_id`
- `RESTRICAO-ELETRICA-HORIZONTE-PERIODO · estagio_inicio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-HORIZONTE-PERIODO · estagio_fim` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-HORIZONTE-DATA · data_inicio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-HORIZONTE-DATA · data_fim` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · estagio_inicio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · estagio_fim` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · data_inicio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · data_fim` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · estagio_inicio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · estagio_fim` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · estagio_inicio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · estagio_fim` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · data_inicio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · data_fim` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · estagio_inicio` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-TRATAMENTO-VIOLACAO-PERIODO · estagio_fim` → `constraints/generic_constraint_bounds.parquet` › `stage_id`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · patamar` → `constraints/generic_constraint_bounds.parquet` › `block_id`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · patamar` → `constraints/generic_constraint_bounds.parquet` › `block_id`
- `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR · patamar` → `constraints/generic_constraint_bounds.parquet` › `block_id`
- `RESTRICAO-ELETRICA-FORMULA-PERIODO-PATAMAR · patamar` → `constraints/generic_constraint_bounds.parquet` › `block_id`
- `RESTRICAO-ELETRICA-FORMULA-DATA-PATAMAR · patamar` → `constraints/generic_constraint_bounds.parquet` › `block_id`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · limite_inferior` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · limite_inferior` → `constraints/generic_constraint_bounds.parquet` › `bound_lower`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR · limite_superior` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`
- `RESTRICAO-ELETRICA-LIMITES-FORMULA-DATA-PATAMAR · limite_superior` → `constraints/generic_constraint_bounds.parquet` › `bound_upper`

### `cortesh.dat`

**Estado:** convertido. **Lido por:** `boundary/`, `boundary_conditions.json`, `scenarios/external_inflow_scenarios.parquet`, `stages.json`, `system/thermals.json`.

- `alfa_cvar, lambda_cvar` → `stages.json` › `stages[].risk_measure`
- `alfa_cvar` → `stages.json` › `stages[].risk_measure.cvar.alpha`
- `lambda_cvar` → `stages.json` › `stages[].risk_measure.cvar.lambda`
- `duracoes_patamares` → `boundary_conditions.json` › `thermals[].commitments[].value_mw`
- `codigos das usinas do corte` → `scenarios/external_inflow_scenarios.parquet` › `value_m3s`

### `cortes*.dat`

**Estado:** lido, não convertido. **Lido por:** `boundary/`.

### `indices.csv`

**Estado:** arquivo de índice, lido para localizar os demais.

Índice das LIBs do deck, nomeado pelo registro `FA` do `dadger`. Cada arquivo LIBs convertido é o que o índice aponta para a sua chave: a família `PARQUE-EOLICO-EQUIVALENTE-*` (renováveis, todas no mesmo arquivo), `HIDRELETRICA-CADASTRO-RESERVATORIO-CURVAJUSANTE` e `RESTRICAO-ELETRICA-ESPECIAL`. Linhas iniciadas por `&` são comentários. Sem `FA`, nenhum arquivo LIBs é lido; uma chave listada sem nome de arquivo, ou cujo arquivo não existe na pasta, é erro, e um arquivo com nome de LIBs que o índice não lista é ignorado, com aviso.

- `demais entradas (inclusive as irmãs -ATIVACAO e -VIOLACAO)` — *não lido.* Os demais arquivos listados no índice não são abertos.

### `caso.dat`

**Estado:** arquivo de índice, lido para localizar os demais.

Nomeia a revisão (`rv0`, `rv1`, ...) cujo índice lista os arquivos de dados. Lido apenas para localizar os demais arquivos do deck.

### `prevs.rvN`

**Estado:** não lido.

Previsões de vazão semanais por posto, entrada do GEVAZP. Não lido: o conversor usa as previsões já consolidadas na seção de previsões de `vazoes.rvN`.

### `postos.dat`

**Estado:** não lido.

Cadastro de postos fluviométricos. Não lido: a ligação usina-posto vem da coluna `posto` de `hidr.dat` (com a alteração `AC NUMPOS`).

### `perdas.dat`

**Estado:** não lido.

Perdas de transmissão nos intercâmbios, arquivo nomeado no índice `arquivos.rvN`. Não lido: as linhas não levam `losses_percent` e a parcela vertimento × perdas da penalidade de intercâmbio não é convertida. Converter exige ler as perdas de cada intercâmbio, emiti-las como `losses_percent` e somar essa parcela ao custo de intercâmbio da linha.

### `cortdeco.rvN / mapcut.rvN`

**Estado:** não lido.

Cortes e mapa de cortes da própria FCF do DECOMP, gravados por uma execução anterior. Não lidos: o bridge importa apenas a FCF de fronteira do NEWAVE (`cortesh.dat` e `cortes*.dat`) para o checkpoint `boundary/`.

### `arquivos de saída do DECOMP`

**Estado:** não lido.

Resultados de uma execução do DECOMP (`relato.rvN`, `dec_oper_*.csv`, `dec_estatfpha.csv`, `sumario.rvN`, `inviab_unic.rvN`, entre outros). Não são entrada da conversão; `compare decomp` lê `relato.rvN`, as tabelas `dec_oper_*.csv` e `dec_estatfpha.csv` para confrontar com a saída do Novomodelo.

## Ainda não convertido

Tudo o que o conversor deixa de fora, reunido em um só lugar. Cada item aparece também no índice acima, junto do arquivo a que pertence.

### Arquivos do deck não lidos

- `prevs.rvN` — *não lido.* Previsões de vazão semanais por posto, entrada do GEVAZP. Não lido: o conversor usa as previsões já consolidadas na seção de previsões de `vazoes.rvN`.
- `postos.dat` — *não lido.* Cadastro de postos fluviométricos. Não lido: a ligação usina-posto vem da coluna `posto` de `hidr.dat` (com a alteração `AC NUMPOS`).
- `perdas.dat` — *não lido.* Perdas de transmissão nos intercâmbios, arquivo nomeado no índice `arquivos.rvN`. Não lido: as linhas não levam `losses_percent` e a parcela vertimento × perdas da penalidade de intercâmbio não é convertida. Converter exige ler as perdas de cada intercâmbio, emiti-las como `losses_percent` e somar essa parcela ao custo de intercâmbio da linha.
- `cortdeco.rvN / mapcut.rvN` — *não lido.* Cortes e mapa de cortes da própria FCF do DECOMP, gravados por uma execução anterior. Não lidos: o bridge importa apenas a FCF de fronteira do NEWAVE (`cortesh.dat` e `cortes*.dat`) para o checkpoint `boundary/`.
- `arquivos de saída do DECOMP` — *não lido.* Resultados de uma execução do DECOMP (`relato.rvN`, `dec_oper_*.csv`, `dec_estatfpha.csv`, `sumario.rvN`, `inviab_unic.rvN`, entre outros). Não são entrada da conversão; `compare decomp` lê `relato.rvN`, as tabelas `dec_oper_*.csv` e `dec_estatfpha.csv` para confrontar com a saída do Novomodelo.

### Registros e campos do deck não convertidos

- `dadger.rvN` › `HA` — *adiado.* Declaração da família de restrições de afluência `HA`/`LA`/`CA` (declaração, limites e coeficientes). Lida pelos leitores do idecomp, sem conversão; diagnóstico `decomp-rha-family-unconverted`, que lista os códigos das restrições. Cada RHA limita a afluência total da usina (incremental mais a defluência de montante e a água em trânsito) na média do estágio, ponderada pelas horas dos patamares, e não em cada patamar; as restrições genéricas do Novomodelo ainda não têm uma variável de afluência no nível do estágio.
- `dadger.rvN` › `LA` — *adiado.* Limites por estágio da família `HA`/`LA`/`CA`; ver `HA`.
- `dadger.rvN` › `CA` — *adiado.* Coeficientes da família `HA`/`LA`/`CA`; ver `HA`.
- `dadger.rvN` › `AC` › `COTARE` — *adiado.* Alteração de um coeficiente do polinômio cota-área. Avisado pelo `check decomp` e pelo `convert decomp`, sem consumidor: a FPHA usa o polinômio de `hidr.dat`. Converter exige sobrepor o coeficiente na tabela efetiva usada pelo ajuste da FPHA.
- `dadger.rvN` › `AC` › `COTVAZ` — *adiado.* Alteração de um coeficiente do polinômio cota-vazão (curva de jusante). Avisado pelo `check decomp` e pelo `convert decomp`, sem consumidor: as curvas de jusante vêm de `polinjus`. Converter exige aplicar a alteração sobre a família de `tailrace_curves.parquet` da usina.
- `dadger.rvN` › `AC` › `NCHAVE` — *adiado.* Alteração do número da curva-chave (cota-vazão) e do nível de jusante da faixa. Avisado pelo `check decomp` e pelo `convert decomp`, sem consumidor: a seleção de família de jusante segue `polinjus`.
- `dadger.rvN` › `AC` › `TIPERH` — *adiado.* Alteração do tipo de perdas hidráulicas. Avisado pelo `check decomp` e pelo `convert decomp`, sem consumidor: o conversor usa o `tipo_perda` de `hidr.dat`. Converter exige sobrepor o tipo na tabela efetiva antes de calcular perdas e produtibilidade.
- `dadger.rvN` › `AC` › `VERTJU` — *adiado.* Consideração da influência do vertimento no canal de fuga. Avisado pelo `check decomp` e pelo `convert decomp`, sem consumidor: o Novomodelo não modela essa influência na cota de jusante, e o diagnóstico `fpha-spill-outside-tailrace` lê o flag do `hidr.dat` sem esta alteração.
- `dadger.rvN` › `CE` › `fator_perdas` — *adiado.* Fator de perdas do contrato de exportação. Lido e ignorado com o diagnóstico `contract-loss-factor-unmapped`: `energy_contracts` do Novomodelo não tem campo equivalente e o fator não é dobrado no preço nem nos limites.
- `dadger.rvN` › `CI` › `fator_perdas` — *adiado.* Fator de perdas do contrato de importação; mesmo tratamento do `CE`.
- `dadger.rvN` › `UH` › `balanco_hidrico_patamar` — *não lido.* Sinalizador de balanço hídrico por patamar. Não lido: o Novomodelo faz o balanço por estágio.
- `dadger.rvN` › `CD` › `nome_curva` — *não lido.* Nome da curva de déficit. Não lido; apenas identificação.
- `dadger.rvN` › `NI` › `tipo_limite` — *não lido.* Tipo do limite de iterações. Não lido: só `iteracoes` é usado no critério `iteration_limit`.
- `dadger.rvN` › `HE` › `forma_calculo_produtibilidades` — *não lido.* Forma de cálculo das produtibilidades da restrição de energia armazenada. Capturada pelo censo de restrições, mas nenhum emissor a consome: a energia é expandida com a produtibilidade acumulada calculada pelo conversor.
- `dadger.rvN` › `HE` › `tipo_valores_produtibilidades` — *não lido.* Tipo dos valores de produtibilidade; capturado e não consumido, como `forma_calculo_produtibilidades`.
- `dadger.rvN` › `HE` › `arquivo_produtibilidades` — *não lido.* Arquivo externo de produtibilidades da restrição; capturado e não consumido, e o arquivo nunca é aberto.
- `dadger.rvN` › `DA` — *não lido.* Retiradas de água para outros usos (desvios) por UHE: usina de retirada, usina de retorno, vazão desviada, percentual de retorno e custo, por estágio. Não lido. Converter exige mapear a retirada para o canal de desvio da usina no Novomodelo e o retorno como afluência à usina de destino.
- `dadger.rvN` › `EA` — *não lido.* ENA dos meses anteriores ao estudo, por REE, para a tendência hidrológica do DECOMP. Não lido: a árvore de cenários vem pronta de `vazoes.rvN` e o estado de afluências passadas da FCF de fronteira é derivado das observações de `vazoes.rvN`.
- `dadger.rvN` › `ES` — *não lido.* ENA das semanas anteriores ao estudo, por REE. Não lido, pelo mesmo motivo de `EA`.
- `dadger.rvN` › `FP` › `janela de turbinamento, número de pontos de discretização` — *não lido.* Não convertidos: o Novomodelo ajusta cada usina de zero ao seu turbinamento máximo, com a sua própria discretização. O diagnóstico `decomp-fp-fit-fields-unconverted` lista os registros que fogem dos valores padrão do DECOMP. A janela de volume é lida (ver `fitting_window`).
- `dadger.rvN` › `FP` › `janela de geração hidráulica, tolerância` — *não lido.* Campos 12 a 14 do `FP`. Não lidos: sem contrapartida no ajuste da FPHA do Novomodelo.
- `dadger.rvN` › `IR` — *não lido.* Opções de geração de relatórios de saída do DECOMP. Sem contrapartida no caso Novomodelo.
- `dadger.rvN` › `MT` — *não lido.* Manutenções programadas das UTEs (fator por estágio). Não lido: a disponibilidade térmica vem só de `CT`. Converter exige multiplicar `disponibilidade` pelo fator ao emitir `thermal_bounds.parquet`.
- `dadger.rvN` › `PD` — *não lido.* Escolha do algoritmo de solução do PL. Parâmetro do solver do DECOMP; sem contrapartida.
- `dadger.rvN` › `PE` — *não lido.* Alteração das penalidades de vertimento, intercâmbio e desvio por submercado. Não lido: `penalties.json` usa os valores padrão do conversor. Converter exige mapear cada `tipo` para o campo de penalidade correspondente. O campo do Novomodelo que o `tipo` 2 sobrepõe (custo de desvio ou folga de retirada de água) não está confirmado.
- `dadger.rvN` › `PV` — *não lido.* Penalidades das variáveis de folga e tolerâncias de viabilidade das restrições. Parâmetros internos do solver do DECOMP; sem contrapartida.
- `dadger.rvN` › `QI` — *não lido.* Tempo de viagem por usina usado no cálculo da ENA. Não lido: só afeta a agregação em energia, que o Novomodelo não faz.
- `dadger.rvN` › `RT` — *adiado.* Retirada das restrições de soleira de vertedouro e de canal de desvio. Lido só pelo aviso `decomp-spill-sill-not-modeled`: `CRISTA` tira dele as linhas de vertedouro e `DESVIO` as de desvio, para todas as usinas do deck. Não há limite a suprimir no caso, porque a soleira não é modelada.
- `dadger.rvN` › `TS` — *não lido.* Tolerâncias do solver do DECOMP. Sem contrapartida.
- `dadger.rvN` › `CS` — *não lido.* Habilita a consistência de dados do DECOMP. Sem contrapartida.
- `dadger.rvN` › `FA` — *arquivo de índice, lido para localizar os demais.* Nome do arquivo índice CSV das LIBs. Lido para localizar o índice; sem `FA`, nenhum arquivo LIBs é lido.
- `dadger.rvN` › `FJ` — *arquivo de índice, lido para localizar os demais.* Nome do arquivo de polinômios de jusante. Lido para localizar o arquivo, sozinho ou junto da chave `HIDRELETRICA-CADASTRO-RESERVATORIO-CURVAJUSANTE` do índice; se os dois apontam arquivos diferentes, é erro.
- `dadger.rvN` › `PU` — *não lido.* Habilita a solução do problema via PL único. Sem contrapartida.
- `dadger.rvN` › `RC` — *não lido.* Inclusão de restrições do tipo escada por mnemônico. Não lido.
- `dadger.rvN` › `TE` — *não lido.* Título do estudo. Não lido.
- `dadger.rvN` › `VT` — *não lido.* Nome do arquivo de cenários de vento. Não lido: a geração eólica vem de `renovaveis`.
- `dadgnl.rvN` › `GL` › `codigo_submercado` — *não lido.* Submercado repetido no registro de despacho comandado. Não lido: o submercado da térmica vem de `TG`.
- `dadgnl.rvN` › `NL` › `codigo_submercado` — *não lido.* Submercado repetido no registro de lag. Não lido: só `codigo_usina` e `lag` são usados.
- `hidr.dat` › `a0..a4_jusante_1..6, referencia_jusante_1..6, numero_polinomios_jusante` — *não lido.* Polinômios cota-vazão de jusante do cadastro. Não lidos: as curvas de jusante de `tailrace_curves.parquet` vêm de `polinjus`; sem `polinjus`, a usina fica com o `canal_fuga_medio` constante.
- `hidr.dat` › `cota_minima, cota_maxima` — *não lido.* Cotas mínima e máxima do reservatório. Não lidas: a geometria usa o polinômio cota-volume avaliado nos volumes limites.
- `hidr.dat` › `volume_vertedouro, volume_desvio` — *adiado.* Volumes de soleira do vertedouro e do canal de desvio. Lidos (com as alterações `AC VSVERT`/`VMDESV`) só pelo aviso `decomp-spill-sill-not-modeled`, que lista as usinas operadas cujo armazenamento inicial fica abaixo de uma soleira num estágio em que o armazenamento pode variar. A soleira não é modelada: o DECOMP a aplica fora do PL, entre iterações, e a regra exata é uma disjunção que exige variáveis inteiras.
- `hidr.dat` › `fator_carga_maximo, fator_carga_minimo` — *não lido.* Fatores de carga máximo e mínimo. Não lidos; o Novomodelo não limita o fator de carga.
- `hidr.dat` › `teif, ip` — *não lido.* Taxas de indisponibilidade forçada e programada. Não lidas na via DECOMP: a disponibilidade vem dos registros `MP` e `FD` do `dadger`.
- `hidr.dat` › `numero_unidades_base, representacao_conjunto` — *não lido.* Número de unidades de base e forma de representação dos conjuntos. Não lidos: os grupos de unidades são derivados de `numero_conjuntos_maquinas` e das colunas por conjunto.
- `hidr.dat` › `influencia_vertimento_canal_fuga` — *adiado.* Sinalizador de influência do vertimento no canal de fuga. Lido só pelo diagnóstico `fpha-spill-outside-tailrace`, que lista as usinas FPHA com sinalizador 0: nelas o DECOMP não ajusta coeficiente de vertimento, e o ajuste do Novomodelo sempre avalia as curvas de jusante sobre a defluência total.
- `hidr.dat` › `empresa, observacao, data` — *não lido.* Metadados do cadastro (empresa, observação, data). Não lidos.
- `vazoes.rvN` › `previsoes_com_postos_artificiais` — *adiado.* Previsões incluindo os postos artificiais de acoplamento. Lidas só para dividir a vazão de um grupo de usinas marcadas `NW` como o NEWAVE a divide (`value_m3s` de `scenarios/external_inflow_scenarios.parquet`, com o aviso `decomp-nw-inflow-split-fallback` quando a divisão não vale); as colunas dos demais postos não são convertidas.
- `vazoes.rvN` › `cenarios_calculados_com_postos_artificiais` — *adiado.* Cenários gerados incluindo postos artificiais. Lidos para o mesmo fim, nos estágios mensais do tronco e no leque terminal, e, no leque terminal, para a vazão das usinas auxiliares de acoplamento (`value_m3s` de `scenarios/external_inflow_scenarios.parquet`).
- `vazoes.rvN` › `numero_aberturas_estagios` — *não lido.* Número de aberturas por estágio. Não lido: a forma da árvore é deduzida dos próprios cenários e das probabilidades.
- `polinjus.csv` › `hidreletrica_curvajusante_polinomio` — *não lido.* Cabeçalho de polinômio por família. Não lido: os segmentos trazem os coeficientes diretamente.
- `polinjus.csv` › `hidreletrica_curvajusante_afogamentoexplicito_padrao` — *não lido.* Habilitação padrão do tratamento de afogamento explícito. Não lida: o Novomodelo escolhe a família pela defluência de jusante sem afogamento explícito.
- `polinjus.csv` › `hidreletrica_curvajusante_afogamentoexplicito_usina` — *não lido.* Habilitação do afogamento explícito por usina. Não lida; ver o card padrão.
- `renovaveis*` › `pee_pot_inst_per` — *não lido.* Potência instalada do parque por período. Não lida: a fonte não controlável do Novomodelo não carrega capacidade instalada.

### Campos do Novomodelo sem origem no deck

- `penalties.json` › `bus.deficit_segments[].depth_mw` — Sempre nulo: a curva global tem um único segmento, de profundidade ilimitada. As profundidades por curva, dadas pelo `limite_superior` de `CD`, ficam em `system/buses.json`.
- `system/thermals.json` › `thermals[].entry_stage_id` — Sempre nulo: térmicas GNL estão ativas em todo o horizonte. Térmicas de `CT` omitem o campo.
- `system/thermals.json` › `thermals[].exit_stage_id` — Sempre nulo: térmicas GNL não saem dentro do horizonte. Térmicas de `CT` omitem o campo.
- `system/hydros.json` › `hydros[].outflow.max_outflow_m3s` — Sempre nulo: o DECOMP não declara defluência máxima cadastral. Um teto de `QDEF` (RHQ de termo único) vai para `constraints/hydro_bounds.parquet`.
- `system/hydros.json` › `hydros[].spillage.min_spillage_m3s` — Sempre nulo: o DECOMP não declara piso de vertimento cadastral.
- `system/hydro_energy_productivity.parquet` › `reference_outflow_m3s` — Sempre nulo: o ρ_eq é uma constante, sem vazão de referência.
- `system/hydro_energy_productivity.parquet` › `specific_productivity_mw_per_m3s_per_m` — Sempre nulo: a produtibilidade específica das usinas FPHA é emitida em `system/hydros.json`.
- `constraints/hydro_unit_group_bounds.parquet` › `min_turbined_m3s` — Sempre nulo: nenhum registro do DECOMP declara turbinamento mínimo por grupo.

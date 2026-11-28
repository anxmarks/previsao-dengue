-- Camada ouro: uma linha por município e semana de ORIGEM t (a última semana observada).
-- Todas as features usam só informação disponível até t, e os alvos são os casos
-- de t+1 a t+4. Assim, cada horizonte é um modelo direto e não há vazamento.
--
-- Atraso de notificação: as features de casos usam casos_est (o nowcast do InfoDengue),
-- que corrige a subnotificação das semanas recentes. Os alvos usam casos, que nas
-- semanas antigas já está revisado.

{% set horizonte = 4 %}

with base as (
    select
        *,
        -- Semana em alta: estimativa maior que a da semana anterior
        coalesce(casos_est > lag(casos_est) over (partition by geocode order by se), false) as em_alta
    from {{ ref('stg_infodengue') }}
),

-- Cada semana sem alta abre um novo trecho; dentro do trecho, as altas são contadas
trechos as (
    select
        *,
        sum(case when em_alta then 0 else 1 end) over (partition by geocode order by se) as trecho
    from base
),

base_alta as (
    select
        *,
        sum(em_alta::integer) over (partition by geocode, trecho order by se) as semanas_alta
    from trechos
),

janelas as (
    select
        geocode,
        municipio,
        se,
        ano_epi,
        semana_epi,
        data_inicio,
        populacao,
        casos,
        casos_est,

        -- Lags de casos (lag0 = semana de origem)
        casos_est                                                    as casos_lag0,
        lag(casos_est, 1) over w                                     as casos_lag1,
        lag(casos_est, 3) over w                                     as casos_lag3,
        lag(casos_est, 7) over w                                     as casos_lag7,
        avg(casos_est) over (w rows between 3 preceding and current row) as casos_media4,
        avg(casos_est) over (w rows between 7 preceding and current row) as casos_media8,
        casos_est - lag(casos_est, 1) over w                         as casos_variacao1,
        lag(casos_est, 2) over w                                     as casos_lag2,
        lag(casos_est, 4) over w                                     as casos_lag4,
        lag(casos_est, 8) over w                                     as casos_lag8,
        semanas_alta,
        casos_est / populacao * 100000                               as incidencia_100k,

        -- Indicadores do próprio InfoDengue na semana de origem
        rt,
        avg(rt) over (w rows between 3 preceding and current row)    as rt_media4,
        prob_rt_maior_1,
        nivel_alerta,

        -- Clima defasado: o efeito do mosquito sobre os casos leva semanas
        tempmed                                                      as tempmed_lag0,
        lag(tempmed, 2) over w                                       as tempmed_lag2,
        lag(tempmed, 4) over w                                       as tempmed_lag4,
        lag(tempmed, 6) over w                                       as tempmed_lag6,
        avg(tempmin) over (w rows between 7 preceding and current row) as tempmin_media8,
        umidmed                                                      as umidmed_lag0,
        lag(umidmed, 2) over w                                       as umidmed_lag2,
        lag(umidmed, 4) over w                                       as umidmed_lag4,
        lag(umidmed, 6) over w                                       as umidmed_lag6,

        -- Ano anterior: média das 4 semanas que, um ano antes, correspondem ao horizonte
        avg(casos) over (w rows between 51 preceding and 48 preceding) as casos_ano_anterior,

        -- Sazonalidade
        sin(2 * pi() * semana_epi / 52.18)                           as semana_sin,
        cos(2 * pi() * semana_epi / 52.18)                           as semana_cos,

        -- Alvos
        {% for h in range(1, horizonte + 1) %}
        lead(casos, {{ h }}) over w                                  as alvo_h{{ h }},
        lead(se, {{ h }}) over w                                     as se_alvo_h{{ h }}{{ "," if not loop.last }}
        {% endfor %}
    from base_alta
    window w as (partition by geocode order by se)
)

select
    *,
    geocode::varchar || '-' || se::varchar as id_origem
from janelas

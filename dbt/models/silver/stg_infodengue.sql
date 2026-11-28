-- Camada prata: tipos corretos, nomes padronizados, uma linha por município e semana.
with fonte as (
    select *
    from {{ source('bronze', 'infodengue') }}
    -- Se houver mais de uma extração carregada, fica a mais recente
    qualify row_number() over (partition by geocode, "SE" order by extraido_em desc) = 1
)

select
    geocode::integer                          as geocode,
    municipio_nome                            as municipio,
    "SE"::integer                             as se,
    ("SE" // 100)::integer                    as ano_epi,
    ("SE" % 100)::integer                     as semana_epi,
    cast(data_iniSE as date)                  as data_inicio,
    casos::integer                            as casos,
    casos_est::double                         as casos_est,
    casos_est_min::double                     as casos_est_min,
    casos_est_max::double                     as casos_est_max,
    p_inc100k::double                         as incidencia_100k,
    "Rt"::double                              as rt,
    p_rt1::double                             as prob_rt_maior_1,
    nivel::integer                            as nivel_alerta,
    pop::integer                              as populacao,
    tempmin, tempmed, tempmax,
    umidmin, umidmed, umidmax,
    extraido_em
from fonte

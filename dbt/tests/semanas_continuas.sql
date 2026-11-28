-- Os lags usam posições de linha, então cada município precisa ter todas as semanas,
-- sem buracos: a distância entre semanas consecutivas deve ser sempre 7 dias.
select *
from (
    select
        geocode,
        se,
        data_inicio - lag(data_inicio) over (partition by geocode order by se) as intervalo
    from {{ ref('stg_infodengue') }}
)
where intervalo is not null and intervalo <> 7

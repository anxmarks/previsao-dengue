-- Falha se houver contagem de casos negativa
select * from {{ ref('stg_infodengue') }}
where casos < 0 or casos_est < 0

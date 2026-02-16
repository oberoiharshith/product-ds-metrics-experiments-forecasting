with base as (
  select
    event_time::date as event_date,
    count(distinct case when event_type in ('file_create','edit','comment','share','view') then user_id end) as dau,
    sum(case when event_type='share' then 1 else 0 end) as shares,
    sum(case when event_type='comment' then 1 else 0 end) as comments
  from stg_events
  group by 1
)
select
  event_date,
  dau,
  (shares + comments) * 1.0 / nullif(dau, 0) as collab_rate
from base;

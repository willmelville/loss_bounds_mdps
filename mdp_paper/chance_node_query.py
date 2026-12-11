# Databricks notebook source
# MAGIC %sql
# MAGIC merge into sandbox.wmelville.mdp_full_chance_nodes a using (
# MAGIC with chance_nodes as (
# MAGIC select b.batter_index, q.inning, b.pitcher_batters_faced, xxhash64(b.bo_state_index,
# MAGIC b.pitcher, p.bullpen_0, p.bullpen_1, p.bullpen_2, p.bullpen_3, p.bullpen_4, p.bullpen_5, p.bullpen_6, p.bullpen_7,
# MAGIC b.batting_order_0, b.batting_order_1, b.batting_order_2, b.batting_order_3, b.batting_order_4, 
# MAGIC b.batting_order_5, b.batting_order_6, b.batting_order_7, b.batting_order_8, b.dh, b.lost_dh, 
# MAGIC b.bench_0, b.bench_1, b.bench_2, b.bench_3, b.pitcher_can_be_subbed) as node_id,
# MAGIC case when b.child_inning > b.inning then q.inning + 1 else q.inning end as child_inning,
# MAGIC b.child_batter_index, b.child_pitcher_batters_faced,
# MAGIC xxhash64(case when b.child_inning > b.inning and q.inning >= 8 then 2 else b.child_bo_state_index end, 
# MAGIC b.child_pitcher, p.bullpen_0, p.bullpen_1, p.bullpen_2, p.bullpen_3, p.bullpen_4, p.bullpen_5, p.bullpen_6, p.bullpen_7,
# MAGIC b.child_batting_order_0, b.child_batting_order_1, b.child_batting_order_2, b.child_batting_order_3, b.child_batting_order_4, 
# MAGIC b.child_batting_order_5, b.child_batting_order_6, b.child_batting_order_7, b.child_batting_order_8, b.child_dh, b.child_lost_dh, 
# MAGIC b.child_bench_0, b.child_bench_1, b.child_bench_2, b.child_bench_3, b.child_pitcher_can_be_subbed) as child_id,
# MAGIC case when b.child_inning > b.inning and q.inning >= 8 then 2 else b.child_node_type end as child_node_type,
# MAGIC b.transition_runs,
# MAGIC b.transition_prob
# MAGIC from sandbox.wmelville.mdp_chance_nodes b
# MAGIC inner join 
# MAGIC (select distinct pitcher, bullpen_0, bullpen_1, bullpen_2, bullpen_3, bullpen_4, 
# MAGIC bullpen_5, bullpen_6, bullpen_7, pitcher_batters_faced, pitcher_can_be_subbed
# MAGIC from sandbox.wmelville.mdp_pitcher_nodes
# MAGIC ) p
# MAGIC on b.pitcher = p.pitcher and b.pitcher_batters_faced = p.pitcher_batters_faced
# MAGIC and b.pitcher_can_be_subbed = p.pitcher_can_be_subbed
# MAGIC inner join
# MAGIC (select distinct inning - 1 as inning, bo_state_index, batter_index
# MAGIC from sandbox.wmelville.mdp_baserunners_outs_innings_batter
# MAGIC where inning < 10 and inning > 3
# MAGIC ) q 
# MAGIC on b.bo_state_index = q.bo_state_index and b.batter_index = q.batter_index
# MAGIC where (p.pitcher_batters_faced > 2 or p.pitcher_can_be_subbed = 0)
# MAGIC ),
# MAGIC
# MAGIC child_vals as (
# MAGIC select 0 as node_type, * from sandbox.wmelville.mdp_full_pitcher_nodes
# MAGIC )
# MAGIC
# MAGIC select a.batter_index, a.inning, a.pitcher_batters_faced, a.node_id, 
# MAGIC sum(a.transition_prob * b.value + a.transition_prob * a.transition_runs) 
# MAGIC as newval,
# MAGIC sum(a.transition_prob * b.epsilon) as new_eps
# MAGIC from chance_nodes a 
# MAGIC left outer join 
# MAGIC child_vals b 
# MAGIC on a.child_node_type = b.node_type and a.child_inning = b.inning
# MAGIC and a.child_batter_index = b.batter_index and a.child_pitcher_batters_faced = b.pitcher_batters_faced
# MAGIC and a.child_id = b.node_id
# MAGIC group by a.batter_index, a.inning, a.pitcher_batters_faced, a.node_id
# MAGIC ) b 
# MAGIC on a.batter_index = b.batter_index and a.inning = b.inning and a.pitcher_batters_faced = b.pitcher_batters_faced and a.node_id = b.node_id 
# MAGIC when matched then update set a.new_value = b.newval, a.new_epsilon = b.new_eps;
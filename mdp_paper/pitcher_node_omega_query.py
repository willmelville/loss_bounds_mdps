# Databricks notebook source
# MAGIC %sql
# MAGIC merge into sandbox.wmelville.mdp_full_pitcher_nodes a1 using (
# MAGIC with pitcher_nodes as (
# MAGIC select p.batter_index, q.inning, p.pitcher_batters_faced,
# MAGIC xxhash64(p.bo_state_index, 
# MAGIC p.pitcher, p.bullpen_0, p.bullpen_1, p.bullpen_2, p.bullpen_3, p.bullpen_4, p.bullpen_5, p.bullpen_6, p.bullpen_7,
# MAGIC p.batting_order_0, p.batting_order_1, p.batting_order_2, p.batting_order_3, p.batting_order_4, 
# MAGIC p.batting_order_5, p.batting_order_6, p.batting_order_7, p.batting_order_8, p.dh, p.lost_dh, 
# MAGIC p.bench_0, p.bench_1, p.bench_2, p.bench_3, p.pitcher_can_be_subbed) as node_id,
# MAGIC p.child_batter_index,
# MAGIC q.inning as child_inning,
# MAGIC p.child_pitcher_batters_faced,
# MAGIC xxhash64(p.child_bo_state_index, p.child_pitcher, p.child_bullpen_0, p.child_bullpen_1, p.child_bullpen_2, 
# MAGIC p.child_bullpen_3, p.child_bullpen_4, p.child_bullpen_5, p.child_bullpen_6, p.child_bullpen_7, 
# MAGIC p.batting_order_0, p.batting_order_1, p.batting_order_2, p.batting_order_3, p.batting_order_4, 
# MAGIC p.batting_order_5, p.batting_order_6, p.batting_order_7, p.batting_order_8, p.dh, p.lost_dh, 
# MAGIC p.bench_0, p.bench_1, p.bench_2, p.bench_3, p.child_pitcher_can_be_subbed) as child_id,
# MAGIC p.child_node_type, 
# MAGIC transition_runs
# MAGIC from 
# MAGIC (select * from
# MAGIC sandbox.wmelville.mdp_pitcher_nodes
# MAGIC ) p 
# MAGIC inner join 
# MAGIC (select distinct inning - 1 as inning, bo_state_index, batter_index
# MAGIC from sandbox.wmelville.mdp_baserunners_outs_innings_batter
# MAGIC where inning < 10 and inning > 3
# MAGIC ) q
# MAGIC on p.batter_index = q.batter_index and p.bo_state_index = q.bo_state_index
# MAGIC where (inning > 0 or pitcher_batters_faced > 2 or pitcher_can_be_subbed = 0) 
# MAGIC and (q.bo_state_index = 0 or pitcher_batters_faced > 2 or pitcher_can_be_subbed = 0)
# MAGIC and ((pitcher_batters_faced = 0 and pitcher_can_be_subbed = 0) or pitcher_batters_faced != 0)
# MAGIC ),
# MAGIC
# MAGIC child_vals as (
# MAGIC select 1 as node_type, * from sandbox.wmelville.mdp_full_chance_nodes
# MAGIC )
# MAGIC
# MAGIC select a.batter_index, a.inning, a.pitcher_batters_faced, a.node_id, 
# MAGIC max(b.omega + 2.31) as new_om --that constant is the constant epsilon + rho * delta defined in the setup notebook 
# MAGIC from pitcher_nodes a 
# MAGIC left outer join
# MAGIC child_vals b 
# MAGIC on a.child_pitcher_batters_faced = b.pitcher_batters_faced 
# MAGIC and a.child_batter_index = b.batter_index
# MAGIC and a.child_node_type = b.node_type and a.child_id = b.node_id
# MAGIC and a.child_inning = b.inning
# MAGIC inner join sandbox.wmelville.mdp_full_pitcher_nodes vals 
# MAGIC on a.batter_index = vals.batter_index and a.inning = vals.inning and a.pitcher_batters_faced = vals.pitcher_batters_faced and a.node_id = vals.node_id
# MAGIC where b.value + a.transition_runs = vals.value --This filter ensures that we use \hat{pi}^* for \hat{pi}, as desired. This also requires that the pitcher node values have converged, so you need to run the value and Epsilon value iteration before the omega value iteration
# MAGIC group by a.batter_index, a.inning, a.pitcher_batters_faced, a.node_id
# MAGIC ) b1
# MAGIC on a1.batter_index = b1.batter_index and a1.node_id = b1.node_id and a1.inning = b1.inning 
# MAGIC and a1.pitcher_batters_faced = b1.pitcher_batters_faced
# MAGIC when matched then update set a1.new_omega = b1.new_om;
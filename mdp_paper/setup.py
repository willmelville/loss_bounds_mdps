# Databricks notebook source
import numpy as np
import pandas as pd
from itertools import chain, combinations, permutations
from matplotlib import pyplot as plt
import random
import json
import tqdm
from operator import itemgetter
from pyspark.sql.types import StructType, StructField, LongType, FloatType, ByteType, BooleanType, StringType

# COMMAND ----------

#define bo_states. I do it manually every time so that the ordering is consistent. Index 4 is always state '1___-0'
bo_states = ['___-0', '__3-0', '_2_-0', '_23-0', '1__-0', '1_3-0', '12_-0',
       '123-0', '___-1', '__3-1', '_2_-1', '_23-1', '1__-1', '1_3-1',
       '12_-1', '123-1', '___-2', '__3-2', '_2_-2', '_23-2', '1__-2',
       '1_3-2', '12_-2', '123-2']

#define a dictionary mapping bo state to transition matrix index
bo_states_indices = {bo_states[i]: i for i in range(24)}


#define a run matrix that gives the number of runs that score as a result of transitioning from the column state to the row state
rmatrix = np.zeros((25, 24))
for i in range(24):
    for j in range(25):
        if j == 24:
            runs_scored = 0
        else:
            start_state = bo_states[i]
            ss_brunners, ss_outs = start_state.split('-')
            ss_nbrunners = sum(c != '_' for c in ss_brunners)
            ss_outs = int(ss_outs)
            end_state = bo_states[j]
            es_brunners, es_outs = end_state.split('-')
            es_nbrunners = sum(c != '_' for c in es_brunners)
            es_outs = int(es_outs)
            
            
            runs_scored = 1 + (ss_nbrunners - es_nbrunners) - (es_outs - ss_outs)
        
        #the matrix value is runs scored plus change in run expectancy
        rmatrix[j,i] = runs_scored 

# COMMAND ----------

# MAGIC %md
# MAGIC ### Node Functions

# COMMAND ----------

#helper function: make all possible 8 person lineup sets given a set of batters and a positional pref list.
#DH is not included because of the weird DH rules
def make_all_lineups(hitters, pref_list, cant_be_subbed_defensively = set()):
    '''
    hitters: set of batter ids

    pref_list: dictionary where keys are positions and values are lists of batter ids

    can't be subbed defensively: set of batters who have to be in the fielding lineup. This is helpful for pruning
    the game tree. If we know a fielder would never be taken out of the lineup, then we can put them in this set
    and ignore that part of the game tree
    '''
    lineups = []
    lineup = []
    for c in set(pref_list['C']) & hitters:
        if c in lineup:
            continue
        else:
            lineup.append(c)
        for fb in set(pref_list['1B']) & hitters:
            if fb in lineup:
                continue
            else:
                lineup.append(fb)
            for sb in set(pref_list['2B']) & hitters:
                if sb in lineup:
                    continue
                else:
                    lineup.append(sb)
                for tb in set(pref_list['3B']) & hitters:
                    if tb in lineup:
                        continue
                    else:
                        lineup.append(tb)
                    for ss in set(pref_list['SS']) & hitters:
                        if ss in lineup:
                            continue
                        else:
                            lineup.append(ss)
                        for lfer in set(pref_list['LF']) & hitters:
                            if lfer in lineup:
                                continue
                            else:
                                lineup.append(lfer)
                            for cfer in set(pref_list['CF']) & hitters:
                                if cfer in lineup:
                                    continue
                                else:
                                    lineup.append(cfer)
                                for rfer in set(pref_list['RF']) & hitters:
                                    if rfer in lineup:
                                        continue
                                    else:
                                        lineup.append(rfer)

                                    if len(lineup) == 8 and cant_be_subbed_defensively <= set(lineup):
                                        #we can make a lineup
                                        lineups.append(frozenset(lineup.copy()))
                                    #remove the rfer
                                    lineup.remove(rfer)
                                #remove the cfer
                                lineup.remove(cfer)
                            #remove the lfer
                            lineup.remove(lfer)
                        #remove the ss
                        lineup.remove(ss)
                    #remove the third baseman
                    lineup.remove(tb)
                #remove the second baseman
                lineup.remove(sb)
            #remove the first baseman
            lineup.remove(fb)
        #remove the catcher
        lineup.remove(c)
    return set(lineups)

# COMMAND ----------

#only define the necessary half game states. 
state_entries = ['inning', 'bo_state_index', 'batter_index', 'pitcher', 'bullpen_0', 'bullpen_1', 'bullpen_2', 'bullpen_3', 'bullpen_4', 'bullpen_5',
                 'bullpen_6', 'bullpen_7', 'batting_order_0', 'batting_order_1', 'batting_order_2', 'batting_order_3', 'batting_order_4', 'batting_order_5',
                 'batting_order_6', 'batting_order_7', 'batting_order_8', 'dh', 'lost_dh', 'bench_0', 'bench_1', 'bench_2', 'bench_3', 'pitcher_batters_faced',
                 'pitcher_can_be_subbed', 'node_type']
sei = {name:i for i, name in enumerate(state_entries)}

# COMMAND ----------

# MAGIC %md
# MAGIC Note the check_tree parameter in all these functions is an artifact of a previous project. For this project, it should/will always be false

# COMMAND ----------

def pitcher_play_at_bat_decision(node, check_tree=True):
    # if the pitcher plays the at bat, we transition to a chance node
    new_node_type = 'chance'
    
    # Copy state dictionary and update node type
    new_state_dict = node.state_dict.copy()
    new_state_dict[sei['node_type']] = new_node_type
    
    #the pitcher may have been subable if it is the start of the inning, but after this they won't be 
    #so set subable to false 
    if new_state_dict[sei['pitcher_batters_faced']] >= 3:
        new_state_dict[sei['pitcher_can_be_subbed']] = True
    else:
        new_state_dict[sei['pitcher_can_be_subbed']] = False
    
    if check_tree:
        # Create a tuple key for the game tree lookup
        key = tuple(new_state_dict)
        
        # If the new state already exists in the game tree, return it
        if key in node.game_tree:
            return node.game_tree[key]
        
        # Otherwise, create a new Node, add to the tree, and return it
        new_node = Node(node.game_tree, new_state_dict)
        node.game_tree[key] = new_node
        return new_node
    else:
        # If tree checking is not needed, return a SimpleNode
        return SimpleNode(new_state_dict)

# COMMAND ----------

def relieve_pitcher(node, pitcher, bullpen, is_pinch_hittable, check_tree = True):
    new_state_dict = node.state_dict.copy()
    #reassign pitcher 
    new_state_dict[sei['pitcher']] = pitcher
    #make the pitcher who was subbed -1 in the bullpen 
    bp_index = bullpen.index(pitcher)
    new_state_dict[sei['bullpen_0'] + bp_index] = -1

    #set pitcher can be subbed to false 
    new_state_dict[sei['pitcher_can_be_subbed']] = False
    new_state_dict[sei['pitcher_batters_faced']] = 0
        
    #next node is chance node
    new_state_dict[sei['node_type']] = 'chance'
        
    #check if the new state dict is already in the game tree
    if check_tree:
        key = tuple(new_state_dict)
        if key in node.game_tree:
            return node.game_tree[key]
        else:
            # If not found, create the node and add it to the game tree
            new_node = Node(node.game_tree, new_state_dict)
            node.game_tree[key] = new_node
            return new_node

    else:
        # Return the states without game tree lookup
        return SimpleNode(new_state_dict)

# COMMAND ----------

def pitcher_node_actions_and_children2(node, is_ph):

    #the pitcher can either play the at bat or be relieved
    actions = []
    children = []

    actions.append('play at bat')
    children.append(pitcher_play_at_bat_decision(node, check_tree = False)) 

    #lastly, the pitcher node can sometimes sub their pitcher. 
    #check if the pitcher can sub  
    if node.state_dict[sei['pitcher_can_be_subbed']]:
        bullpen_list = list(node.state_dict[sei['bullpen_0']: sei['bullpen_7'] + 1])
        for p in bullpen_list:
            if p == -1:
                continue
                
            actions.append(f'relief pitcher {p}')
            children.append(relieve_pitcher(node, p, bullpen_list, is_ph, check_tree = False))
    
    return actions, children

# COMMAND ----------

def chance_node_actions_and_children(node, check_tree = True):
    # get the batter and pitcher
    batter = node.state_dict[sei['batting_order_0'] + node.state_dict[sei['batter_index']]]
    if batter == 10:
        batter = node.state_dict[sei['dh']]
        if batter == -1:
            #we have no dh, so the pitcher bats
            batter = 'pitcher'
    pitcher = node.state_dict[sei['pitcher']]
    
    #get the transition matrix when this batter faces this pitcher
    tmatrix = matchup_dict[pitcher][batter]

    #get the starting baserunner outs state
    start_state = node.state_dict[sei['bo_state_index']]
    end_state_dist =  tmatrix[:,start_state]

    #we will have a child node for every possible end state.
    children = []
    actions = []
    possible_end_states = np.argwhere(end_state_dist)[:,0]
    action_probs = end_state_dist[possible_end_states].tolist()
    for end_state in possible_end_states:
        #append action and action prob 
        if end_state == 24:
            actions.append('transition from ' + bo_states[start_state] + ' to end of inning')
            
        else:
            actions.append('transition from ' + bo_states[start_state] + ' to ' + bo_states[end_state])

        #calculate the new node state
        new_state_dict = node.state_dict.copy()

        #iterate on batter
        new_state_dict[sei['batter_index']] = (new_state_dict[sei['batter_index']] + 1) % 9

        #iterate on pitcher batters faced and update pitcher can sub if necessary 
        if new_state_dict[sei['pitcher_batters_faced']] < 3:
            new_state_dict[sei['pitcher_batters_faced']] += 1
        if new_state_dict[sei['pitcher_batters_faced']] >= 3 and new_state_dict[sei['pitcher_can_be_subbed']] == False:
            new_state_dict[sei['pitcher_can_be_subbed']] = True

        #update the baserunner out state. If the end state is 24, the three outs state, then we need to switch innings
        if end_state == 24:
            new_state_dict[sei['inning']] += 1

            if new_state_dict[sei['inning']] <= 9:
                #the new bo index is 0
                new_state_dict[sei['bo_state_index']] = 0
            else:
                #tenth inning or later, the bo index is 2
                new_state_dict[sei['bo_state_index']] = 2

            #the pitcher can be subbed at the start of the next inning
            new_state_dict[sei['pitcher_can_be_subbed']] = True

            #if it's after the ninth inning, we end the game 
            if new_state_dict[sei['inning']] > 9:
                new_state_dict[sei['node_type']] = 'terminal'
            else:
                #the game hasn't ended yet, so we need a pitcher node
                new_state_dict[sei['node_type']] = 'pitcher'

        else:
            #the node after a chance node that doesn't end the game is a pitcher node
            new_state_dict[sei['bo_state_index']] = end_state
            new_state_dict[sei['node_type']] = 'pitcher'

        #append the node to the children list
        #check if the new state dict is already in the game tree
        if check_tree:
            key = tuple(new_state_dict)
            if key in node.game_tree:
                #the new node is already in the tree, so append it
                children.append(node.game_tree[key])
            else:
                #the new node is not in the tree, so define the new node and append it
                new_node = Node(node.game_tree, new_state_dict)
                node.game_tree[key] = new_node
                children.append(new_node)
        else:
            children.append(SimpleNode(new_state_dict))

    return actions, action_probs, children

# COMMAND ----------

class SimpleNode:
    '''
    Node not in a game tree. This node just has a state dict, actions, and children. It is used in the simulations of the MCTS when we 
    don't need to save the nodes, so we don't have to check if it's in the game tree.

    Attributes:
    state_dict: this is called state_dict because it was copied from earlier code where I used a dictionary, but really it is a vector 

    actions: list of action that correspond to the list of children

    children: list of nodes that this node transitions to if it takes the corresponding action in the action list

    is_expanded: bool that is True if the node's actions and children have been defined and False otherwise
    '''

    def __init__(self, state_dict):
        
        self.state_dict = state_dict
        self.is_expanded = False

    #this function is the "expand" step from the reference I cited above
    def define_actions_and_children(self):

        nodetype = self.state_dict[sei['node_type']]
        if nodetype == 'pitcher':
            self.actions, self.children = pitcher_node_actions_and_children(self, False)
        elif nodetype == 'chance':
            self.actions, self.action_probs, self.children = chance_node_actions_and_children(self, False)
        elif nodetype == 'terminal':
            #it's a terminal node 
            self.actions, self.children = [], []
        
        self.is_expanded = True

# COMMAND ----------

# MAGIC %md
# MAGIC ### Defining Possible States

# COMMAND ----------

#get the lineup. I'm going to use the mariners opening day lineup (index 26) against the astros pitchers (index 24)
i = 24

#load team positioning dictionary
with open('new_team_pref_dicts.json', 'r') as f:
  team_pref_dicts = json.load(f)

start_node_df = pd.read_csv('new_start_nodes.csv')

bo = list(start_node_df[['home_batting_order_' + str(i) for i in range(9)]].values[26])
#get the dh
dh_ind = np.argwhere(bo == 10)
lost_dh = False
dh = start_node_df.home_dh.values[26]

#define the bench
bench = [-1, -1, -1, -1]

#get the starting pitcher and bullpen
bullpen = list(start_node_df[['home_bullpen_0', 'home_bullpen_1', 'home_bullpen_2', 'home_bullpen_3', 'home_bullpen_4', 'home_bullpen_5', 'home_bullpen_6', 'home_bullpen_7']].values[i])
#remove hunter brown and jose urquidy since they were starters in 2023. Also remove Seth Martinez and replace him with pressly. 
#likewise remove blanco and replace him with maton since blanco ended up starting a lot in 2023 and is a starter now.
bullpen.remove(686613)
bullpen.remove(664353)
bullpen.remove(661527)
bullpen.remove(669854)
bullpen.append(519151)
bullpen.append(664208)
bullpen.append(-1)
bullpen.append(-1)
#switch the starting pitcher from Framber to Verlander since the Mariners lineup is more of a vs RHP lineup (Kelenic, La Stella)
pitcher = 434378

#define possible lineups (there should only be 1)
batters = set(bo) | {dh}
batters.discard(10)
lineup_batters = set(batters)
lineup_batters.discard(dh)
possible_lineups = make_all_lineups(lineup_batters, team_pref_dicts[start_node_df.team.values[26]])
assert len(possible_lineups) == 1

# COMMAND ----------

#define a start state
start_state = pd.DataFrame({'inning': 1, 'bo_state_index': 0, 'batter_index': 0, 'pitcher': pitcher}, index = [0])
start_state[['bullpen_' + str(i) for i in range(8)]] = bullpen
start_state[['batting_order_' + str(i) for i in range(9)]] = bo 
start_state['dh'] = dh
start_state['lost_dh'] = lost_dh 
start_state[['bench_' + str(i) for i in range(4)]] = bench
start_state['pitcher_batters_faced'] = 0
start_state['pitcher_can_be_subbed'] = 0
start_state['node_type'] = 'pitcher'

# COMMAND ----------

#get matchup info
pitchers = set(start_state[['pitcher'] + ['bullpen_' + str(i) for i in range(8)]].values[0])
pitchers.discard(-1)

# COMMAND ----------

# MAGIC %run ./matchup_projections

# COMMAND ----------

#other necessary variables
subable_hitters = set()
re = pbp.groupby('state', as_index = False).agg(run_expectancy = ('runs_roi', 'mean'))
re['bo_state_index'] = [bo_states_indices[i] for i in re.state.values]
re_dict = dict(zip(re.bo_state_index.values, re.run_expectancy.values))

# COMMAND ----------

#use play by play data to figure out the worst case expected runs with bases loaded and no outs
bl_no = pbp.loc[pbp.state=='123-0']
bl_no['is_bot_of_inning'] = [int(bl_no.half_inning.str.split(' ').values[i][-1]) for i in range(bl_no.shape[0])]
bl_no['home_team_id'] = [bl_no.game_id.values[i][:3] for i in range(bl_no.shape[0])]
bl_no['batter_team'] = bl_no.home_team_id.values
bl_no.loc[bl_no.is_bot_of_inning == 0, 'batter_team'] = bl_no.loc[bl_no.is_bot_of_inning == 0, 'away_team_id']

#the braves were the best offense in 2023 
braves = bl_no.loc[(bl_no.year == 2023) & (bl_no.batter_team == 'ATL')]
print(braves.runs_roi.mean(), braves.shape[0])

#the rockies were the worst defense in 2023
rock = bl_no.loc[(bl_no.year == 2023) & ((bl_no.home_team_id == 'COL') | (bl_no.away_team_id == 'COL')) & (bl_no.batter_team != 'COL')]
print(rock.runs_roi.mean(), rock.shape[0])

# COMMAND ----------

#the rockies allowed 5.91 runs per game in 2023, which is about 0.657 per inning. Our game has 6 innings. The worst case scenario for allowing runs would be bases loaded nobody out in the 4th. The rockies allowed 2.9375 runs on average for the rest of the inning with bases loaded and nobody out. If we take 5 * 0.657 for innings 5-9 and then add 2.9375 for bases loaded in the fourth, we get:
5*0.657 + 2.9375
#thus, 7 runs should be a "defensible" upper bound for rho

# COMMAND ----------

#constants:
#Here is where you change the delta value
delta = 0.21

#epsilon we calculated as 4 * delta 
epsilon = 4*delta

#upper bound on rho
rho = 7

#estimate the error of each PA so that we can have better initialized values for Epsilon and Omega
error_per_pa = epsilon + rho * delta

# COMMAND ----------

epsilon

# COMMAND ----------

#now we need to define and save the grid of all possible states for this game, starting with baserunner, out, inning, and batter index states

innings = pd.DataFrame(data = [1,2,3,4,5,6,7,8,9,10], columns = ['inning'])
bo = pd.DataFrame({'bo_state': list(bo_states_indices.keys()), 'bo_state_index': list(bo_states_indices.values())})
bi = pd.DataFrame(data = np.arange(9), columns = ['batter_index'])
bo_i_bi = bo.merge(bi, how = 'cross').merge(innings, how = 'cross')

#define the expected runs values
bo_i_bi = bo_i_bi.merge(pd.DataFrame(data = zip(re_dict.keys(), re_dict.values()), columns = ['bo_state_index', 'value']), on = 'bo_state_index')
half_inn_val = re_dict[bo_states_indices['___-0']]
tenth_inn_val = re_dict[bo_states_indices['_2_-0']]
half_inn_err_val = error_per_pa * 4
bo_i_bi['err_value'] = half_inn_err_val
for i in range(1, 11):
    if i == 9:
        continue
    else:
        bo_i_bi.loc[bo_i_bi.inning == i, 'value'] += (9-i) * half_inn_val
        bo_i_bi.loc[bo_i_bi.inning == i, 'err_value'] += (9-i) * half_inn_err_val

schema = StructType([
    StructField('bo_state', StringType(), True),
    StructField('bo_state_index', ByteType(), True),
    StructField('batter_index', ByteType(), True),
    StructField('inning', ByteType(), True),
    StructField('value', FloatType(), True),
    StructField('err_value', FloatType(), True)
])

spark.createDataFrame(bo_i_bi, schema = schema).write.format('delta').mode('overwrite').option('overwriteSchema', 'true').saveAsTable('sandbox.wmelville.mdp_baserunners_outs_innings_batter')

# COMMAND ----------

#next all possible batter lineups and benches. There should only be 1
lineups = start_state[['batting_order_' + str(i) for i in range(9)] + ['bench_0', 'bench_1', 'bench_2', 'bench_3', 'dh']].copy()
lineups['lost_dh'] = 0
lineups['is_admissable_defensively'] = 1

# COMMAND ----------

spark.createDataFrame(lineups).write.format('delta').mode('overwrite').option('overwriteSchema', 'true').saveAsTable('sandbox.wmelville.mdp_off_states')

# COMMAND ----------

#lastly we need all the pitcher states
pitchers = start_state[['pitcher', 'bullpen_0', 'bullpen_1', 'bullpen_2', 'bullpen_3', 'bullpen_4', 'bullpen_5',
       'bullpen_6', 'bullpen_7']]

state = list(pitchers.values[0])
queue = [state]
pitcher_states = pd.DataFrame()
visited_pstates = set()
while len(queue) > 0:
    n = queue.pop(0)
    if tuple(n) in visited_pstates:
        continue
    visited_pstates.add(tuple(n))
    pitcher_states = pd.concat((pitcher_states, pd.DataFrame(data = np.array(n).reshape((1,-1)), columns = ['pitcher', 'bullpen_0', 'bullpen_1', 'bullpen_2', 'bullpen_3', 'bullpen_4', 'bullpen_5', 'bullpen_6', 'bullpen_7'], index = [0])))
    #each pitcher in the pen can come in for the current pitcher
    for j, p in enumerate(n):
        if p == -1:
            continue
        if j == 0:
            continue
        else:
            newstate = n.copy()
            newstate[0] = p
            newstate[j] = -1
            if tuple(newstate) not in visited_pstates:
                queue.append(newstate)
                
 #we need to duplicate the pitcher states 4 times, once for each of 0, 1, 2, or 3+ batters faced
ps1 = pitcher_states.copy()
ps1['pitcher_batters_faced'] = 0    
ps2 = pitcher_states.copy()
ps2['pitcher_batters_faced'] = 1 
ps3 = pitcher_states.copy()
ps3['pitcher_batters_faced'] = 2  
ps4 = pitcher_states.copy()
ps4['pitcher_batters_faced'] = 3       
ps = pd.concat((ps1, ps2, ps3), ignore_index = True)
#at the start of an inning, a pitcher can sub regardless of batters faced, so we need to duplicate that. Note, after the first inning, the pitcher won't start the inning with 0 batters faced because 
#the pitcher substitution happens after the def sub node, so the pitcher who can be subbed has to have pitched in the prior inning. In other words, a pitcher with 0 batters faced can never be subbed
ps['pitcher_can_be_subbed'] = False
ps2 = ps.loc[(ps.pitcher_batters_faced != 0)]
ps2['pitcher_can_be_subbed'] = True
ps4['pitcher_can_be_subbed'] = True
pitcher_states = pd.concat((ps, ps2, ps4), ignore_index = True)
del ps
del ps1
del ps2
del ps3
del ps4 
spark.createDataFrame(pitcher_states).write.format('delta').mode('overwrite').option('overwriteSchema', 'true').saveAsTable('sandbox.wmelville.mdp_pit_states')

# COMMAND ----------

node_types = pd.DataFrame(data = ['pitcher', 'chance', 'terminal'], columns = ['node_type'])
spark.createDataFrame(node_types).write.format('delta').mode('overwrite').option('overwriteSchema', 'true').saveAsTable('sandbox.wmelville.mdp_node_types')

# COMMAND ----------

#define the dims of each dimension. This way I can store small ints for each part of the state instead of bigger ints or strings or whatever
state_dims_dict = dict()
state_dims = []
for se in state_entries:
    if se in bo_i_bi.columns: #these values range from 0 to at most 24 for the bo_state_index, so we don't need to change them they will already fit in a tiny int
        vals = np.sort(bo_i_bi[se].unique())
        newdict = {name:i for i, name in enumerate(vals)}
    elif se in lineups.columns:
        vals = lineups[se].unique()
        newdict = {name: i for i, name in enumerate(vals)}
    elif se in pitcher_states.columns:
        vals = pitcher_states[se].unique()
        newdict = {name: i for i, name in enumerate(vals)}
    elif se in node_types:
        vals = node_types.values[:,0]
        newdict = {name: i for i, name in enumerate(vals)}

    state_dims.append(vals.size)
    state_dims_dict[se] = newdict

# COMMAND ----------

#when I run the sql queries that define all the nodes, I filter on bo_i_bi, so these assertions ensure that the coordinates are ordered correctly so the filtering should work fine
#also some of these assertions just make sure I filter right in sql
assert np.all(np.array(list(state_dims_dict['inning'].keys())) == np.array(list(state_dims_dict['inning'].values()))+1)
assert np.all(np.array(list(state_dims_dict['bo_state_index'].keys())) == np.array(list(state_dims_dict['bo_state_index'].values())))
assert np.all(np.array(list(state_dims_dict['batter_index'].keys())) == np.array(list(state_dims_dict['batter_index'].values())))
assert np.all(np.array(list(state_dims_dict['pitcher_batters_faced'].keys())) == np.array(list(state_dims_dict['pitcher_batters_faced'].values())))
assert state_dims_dict['pitcher_can_be_subbed'][False] == 0
assert state_dims_dict['pitcher_can_be_subbed'][True] == 1
assert state_dims_dict['lost_dh'][False] == 0
assert bo_states_indices['___-0'] == 0
assert bo_states_indices['_2_-0'] == 2
assert state_dims_dict['node_type']['pitcher'] == 0
assert state_dims_dict['node_type']['chance'] == 1
assert state_dims_dict['node_type']['terminal'] == 2

# COMMAND ----------

precomputed_lookup = {
    (i, val): state_dims_dict[i][val] for i in state_entries for val in state_dims_dict[i]
}

# COMMAND ----------

lups = lineups[['batting_order_0',
 'batting_order_1',
 'batting_order_2',
 'batting_order_3',
 'batting_order_4',
 'batting_order_5',
 'batting_order_6',
 'batting_order_7',
 'batting_order_8',
 'dh',
 'lost_dh',
 'bench_0',
 'bench_1',
 'bench_2',
 'bench_3']]

# COMMAND ----------

#define pitcher node transitions
query = """
select 2 as inning, bo_state_index, batter_index, pitcher, bullpen_0, bullpen_1, bullpen_2, bullpen_3, bullpen_4, bullpen_5, bullpen_6, bullpen_7,
1 as batting_order_0, 1 as batting_order_1, 1 as batting_order_2, 1 as batting_order_3, 1 as batting_order_4, 1 as batting_order_5, 1 as batting_order_6,
1 as batting_order_7, 1 as batting_order_8, 1 as dh, False as lost_dh, 1 as bench_0, 1 as bench_1, 1 as bench_2, 1 as bench_3, pitcher_batters_faced,
pitcher_can_be_subbed, 'pitcher' as node_type, False as is_pinch_hittable
from (
select distinct bo_state_index, batter_index from sandbox.wmelville.mdp_baserunners_outs_innings_batter where inning < 11)
cross join sandbox.wmelville.mdp_pit_states
"""

pitdf = spark.sql(query).toPandas()
pitdf[lups.columns] = start_state[lups.columns].values[0]

# COMMAND ----------

pn_cols = ['bo_state_index', 'batter_index', 'pitcher', 'bullpen_0', 'bullpen_1',
       'bullpen_2', 'bullpen_3', 'bullpen_4', 'bullpen_5', 'bullpen_6',
       'bullpen_7', 'batting_order_0', 'batting_order_1', 'batting_order_2', 'batting_order_3',
       'batting_order_4', 'batting_order_5', 'batting_order_6', 'batting_order_7', 'batting_order_8',
       'dh', 'lost_dh', 'bench_0', 'bench_1', 'bench_2', 'bench_3',
        'pitcher_batters_faced', 'pitcher_can_be_subbed',
       'node_type', 'is_ph', 'child_bo_state_index', 'child_batter_index',
       'child_pitcher', 'child_bullpen_0', 'child_bullpen_1',
       'child_bullpen_2', 'child_bullpen_3', 'child_bullpen_4',
       'child_bullpen_5', 'child_bullpen_6', 'child_bullpen_7',
       'child_batting_order_0', 'child_batting_order_1', 'child_batting_order_2', 
       'child_batting_order_3',
       'child_batting_order_4', 'child_batting_order_5', 'child_batting_order_6', 
       'child_batting_order_7', 'child_batting_order_8',
       'child_dh', 'child_lost_dh', 'child_bench_0', 'child_bench_1', 
       'child_bench_2', 'child_bench_3', 
       'child_pitcher_batters_faced', 'child_pitcher_can_be_subbed',
       'child_node_type', 'child_is_ph', 'transition_runs']

def define_pitcher_nodes(pdf):
    pdf_np = pdf.values

    #preallocate arrays 
    estimated_size = pdf_np.shape[0] * 6
    vals = np.empty((estimated_size, 61))

    idx = 0
    for row in pdf_np:
        st = row[:-1]
        is_ph = row[-1]
        n = SimpleNode(st)
        n.actions, n.children = pitcher_node_actions_and_children2(n, is_ph)
        lookup_keys = list(zip(state_entries, n.state_dict))
        getter = itemgetter(*lookup_keys)
        row_ints = np.array(getter(precomputed_lookup))
        for j, c in enumerate(n.children):
            newdf = np.empty(61)
            newdf[:29] = row_ints[1:]
            newdf[29] = is_ph
            lookup_keys = list(zip(state_entries, c.state_dict))
            getter = itemgetter(*lookup_keys)
            c_ints = np.array(getter(precomputed_lookup))
            newdf[30:59] = c_ints[1:]
            newdf[59] = is_ph
            if n.actions[j] == 'intentional walk': #this is an artifact of an old project. Intentional walks aren't allowed in this code because it would give a policy that doesn't "absorb"
                newdf[60] = rmatrix[c.state_dict[sei['bo_state_index']], n.state_dict[sei['bo_state_index']]]
            else:
                newdf[60] = 0

            vals[idx] = newdf
            idx += 1

    return pd.DataFrame(data = vals[:idx], columns = pn_cols)

schema = StructType(
    [StructField(i, ByteType(), True) for i in pn_cols[:29]] + 
    [StructField('is_ph', BooleanType(), True)] + 
    [StructField(i, ByteType(), True) for i in pn_cols[30:59]] + 
    [StructField('child_is_ph', BooleanType(), True), StructField('transition_runs', FloatType(), True)]
    )

def process_rows(iterator):
    for pdf in iterator:
        yield define_pitcher_nodes(pdf)

results_df = spark.createDataFrame(pitdf).repartition(32).mapInPandas(process_rows, schema)

results_df.write.format('delta').mode('overwrite').option('overwriteSchema', 'true').saveAsTable('sandbox.wmelville.mdp_pitcher_nodes')

# COMMAND ----------

#chance nodes

query = """
select 1 as inning, bo_state_index, batter_index, 
pitcher, 1 as bullpen_0, 1 as bullpen_1, 1 as bullpen_2,
1 as bullpen_3, 1 as bullpen_4, 1 as bullpen_5, 1 as bullpen_6,
1 as bullpen_7,
batting_order_0, batting_order_1, batting_order_2,
batting_order_3, batting_order_4, batting_order_5, 
batting_order_6, batting_order_7, batting_order_8,
dh, lost_dh, bench_0, bench_1, bench_2, bench_3,
pitcher_batters_faced, pitcher_can_be_subbed,
'chance' as node_type
from 
(select distinct bo_state_index, batter_index
from sandbox.wmelville.mdp_baserunners_outs_innings_batter)
cross join (select distinct pitcher, pitcher_batters_faced, pitcher_can_be_subbed
from sandbox.wmelville.mdp_pit_states
where not pitcher_can_be_subbed or pitcher_batters_faced > 2)
cross join sandbox.wmelville.mdp_off_states
"""

chance_df = spark.sql(query).toPandas()
#set the bullpen with something real just so the lookup keys function works
chance_df[['bullpen_' + str(i) for i in range(8)]] = start_state[['bullpen_' + str(i) for i in range(8)]].values[0]

# COMMAND ----------

chance_node_columns = ['inning',
 'bo_state_index',
 'batter_index',
 'pitcher',
 'batting_order_0',
 'batting_order_1',
 'batting_order_2',
 'batting_order_3',
 'batting_order_4',
 'batting_order_5',
 'batting_order_6',
 'batting_order_7',
 'batting_order_8',
 'dh',
 'lost_dh',
 'bench_0',
 'bench_1',
 'bench_2',
 'bench_3',
 'pitcher_batters_faced',
 'pitcher_can_be_subbed',
 'node_type']

cdf_cols = chance_node_columns + ['child_' + str(i) for i in chance_node_columns] + ['transition_runs', 'transition_prob', 'is_bat_child']

def define_chance_nodes(pdf):
    pdf_np = pdf.values

    #preallocate arrays 
    estimated_size = pdf_np.shape[0] * 15
    vals = np.empty((estimated_size, 47))

    idx = 0
    for row in pdf_np:
        st = row
        n = SimpleNode(st)
        n.define_actions_and_children()
        lookup_keys = list(zip(state_entries, n.state_dict))
        getter = itemgetter(*lookup_keys)
        row_ints = np.array(getter(precomputed_lookup))
        is_bat_child = np.any([c.state_dict[sei['node_type']] == 'batter' for c in n.children])
        if not is_bat_child:
            assert np.any([c.state_dict[sei['node_type']] == 'pitcher' for c in n.children])

        for j,c in enumerate(n.children):
            newdf = np.empty(47)
            newdf[:22] = row_ints[np.r_[0:4, 12:30]]
            lookup_keys = list(zip(state_entries, c.state_dict))
            getter = itemgetter(*lookup_keys)
            c_ints = np.array(getter(precomputed_lookup))
            newdf[22:44] = c_ints[np.r_[0:4, 12:30]]
            if c.state_dict[sei['inning']] == n.state_dict[sei['inning']]:
                newdf[44] = rmatrix[c.state_dict[sei['bo_state_index']], n.state_dict[sei['bo_state_index']]]
            else:
                newdf[44] = 0

            newdf[45] = n.action_probs[j]

            newdf[46] = is_bat_child


            vals[idx] = newdf
            idx += 1
    
    return pd.DataFrame(data = vals[:idx], columns = cdf_cols)

schema = StructType(
    [StructField(i, ByteType(), True) for i in cdf_cols[:-3]] + 
    [StructField('transition_runs', FloatType(), True), StructField('transition_prob', FloatType(), True),StructField('is_bat_child', BooleanType(), True)] 
   )

def process_rows2(iterator):
    for pdf in iterator:
        yield define_chance_nodes(pdf)

results_df = spark.createDataFrame(chance_df).repartition(32).mapInPandas(process_rows2, schema)

results_df.write.format('delta').mode('overwrite').option('overwriteSchema', 'true').saveAsTable('sandbox.wmelville.mdp_chance_nodes')

# COMMAND ----------

#define the pitcher nodes and their values
query = """
create or replace table sandbox.wmelville.mdp_full_pitcher_nodes as (
select p.batter_index, q.inning, p.pitcher_batters_faced, xxhash64(p.bo_state_index,
pitcher, bullpen_0, bullpen_1, bullpen_2, bullpen_3, bullpen_4, bullpen_5, bullpen_6, bullpen_7,
batting_order_0, batting_order_1, batting_order_2, batting_order_3, batting_order_4, 
batting_order_5, batting_order_6, batting_order_7, batting_order_8, dh, lost_dh, 
bench_0, bench_1, bench_2, bench_3, pitcher_can_be_subbed) as node_id,
q.value, q.value as new_value,
q.err_value as epsilon, q.err_value as new_epsilon,
q.err_value as omega, q.err_value as new_omega
from (select distinct bo_state_index, batter_index, pitcher, bullpen_0, bullpen_1, bullpen_2, bullpen_3, bullpen_4, bullpen_5, bullpen_6, bullpen_7,
batting_order_0, batting_order_1, batting_order_2, batting_order_3, batting_order_4, 
batting_order_5, batting_order_6, batting_order_7, batting_order_8, dh, lost_dh, 
bench_0, bench_1, bench_2, bench_3, pitcher_batters_faced, pitcher_can_be_subbed, is_ph from
sandbox.wmelville.mdp_pitcher_nodes
) p 
inner join 
(select distinct inning - 1 as inning, bo_state_index, batter_index,
value, err_value
from sandbox.wmelville.mdp_baserunners_outs_innings_batter
where inning < 10 and inning > 3
) q
on p.batter_index = q.batter_index and p.bo_state_index = q.bo_state_index
where (inning > 0 or pitcher_batters_faced > 2 or pitcher_can_be_subbed = 0) 
and (q.bo_state_index = 0 or pitcher_batters_faced > 2 or pitcher_can_be_subbed = 0)
and ((pitcher_batters_faced = 0 and pitcher_can_be_subbed = 0) or pitcher_batters_faced != 0)
)
"""

spark.sql(query)

# COMMAND ----------

#define the chance nodes and their values
query = """
create or replace table sandbox.wmelville.mdp_full_chance_nodes as (
select b.batter_index, q.inning, p.pitcher_batters_faced, xxhash64(b.bo_state_index, 
b.pitcher, p.bullpen_0, p.bullpen_1, p.bullpen_2, p.bullpen_3, p.bullpen_4, p.bullpen_5, p.bullpen_6, p.bullpen_7,
b.batting_order_0, b.batting_order_1, b.batting_order_2, b.batting_order_3, b.batting_order_4, 
b.batting_order_5, b.batting_order_6, b.batting_order_7, b.batting_order_8, b.dh, b.lost_dh, 
b.bench_0, b.bench_1, b.bench_2, b.bench_3, b.pitcher_can_be_subbed) as node_id, 
q.value, q.value as new_value,
q.err_value as epsilon, q.err_value as new_epsilon,
q.err_value as omega, q.err_value as new_omega
from 
(
select distinct bo_state_index, batter_index, pitcher,  
b.batting_order_0, b.batting_order_1, b.batting_order_2, b.batting_order_3, b.batting_order_4, 
b.batting_order_5, b.batting_order_6, b.batting_order_7, b.batting_order_8, b.dh, b.lost_dh, 
b.bench_0, b.bench_1, b.bench_2, b.bench_3, b.pitcher_batters_faced, b.pitcher_can_be_subbed
from sandbox.wmelville.mdp_chance_nodes b 
) b
inner join 
(select distinct pitcher, bullpen_0, bullpen_1, bullpen_2, bullpen_3, bullpen_4, 
bullpen_5, bullpen_6, bullpen_7, pitcher_batters_faced, pitcher_can_be_subbed
from sandbox.wmelville.mdp_pitcher_nodes
) p
on b.pitcher = p.pitcher and b.pitcher_batters_faced = p.pitcher_batters_faced
and b.pitcher_can_be_subbed = p.pitcher_can_be_subbed
inner join
(select distinct inning - 1 as inning, bo_state_index, batter_index,
value, err_value
from sandbox.wmelville.mdp_baserunners_outs_innings_batter
where inning < 10 and inning > 3
) q 
on b.bo_state_index = q.bo_state_index and b.batter_index = q.batter_index
where (p.pitcher_batters_faced > 2 or p.pitcher_can_be_subbed = 0)
)
"""

spark.sql(query)

# COMMAND ----------

epsilon + delta * rho

# COMMAND ----------

delta, rho, delta * rho

# COMMAND ----------

# MAGIC %md
# MAGIC Once the setup is done, you need to edit the constant in the pitcher_node_omega_query notebook and the pitcher_node_query notebook to be equal to epsilon + delta * rho from above. Then you need to run the pitcher_node_query value iteration to convergence because that gives the policy that we use in the omega query. Once the pitcher node query value iteration has converged, then you can run the omega value iteration.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Result Plots

# COMMAND ----------

#Results
query = """
select *, epsilon + omega as bound 
from sandbox.wmelville.mdp_unc_test_results_2 
where inning is null
order by delta, inning
"""

df = spark.sql(query).toPandas()
plt.plot(df.delta.values, df.bound.values, 'ko--')
plt.xlabel(r'$\delta$', fontsize = 18)
plt.ylabel(r"$\alpha'$", fontsize = 18)
# plt.yticks([0,5,10,15,20,25,30,35,40,45,50])
plt.show()

# COMMAND ----------

query = """
select *, epsilon + omega as bound 
from sandbox.wmelville.mdp_unc_test_results_2 
where inning is not null
order by delta, inning
"""

df = spark.sql(query).toPandas()

shapes = ['>', 'D', 'o', 's', 'X']
for i, delta in enumerate([0.01, 0.06, 0.11, 0.16, 0.21]):
    d = df.loc[df.delta.astype(float) == delta]
    plt.plot(d.inning.values + 1, d.bound.values, 'k' + shapes[i] + '--', label = r'$\delta = $'+ str(delta))
plt.legend()
plt.xlabel('Starting Inning', fontsize = 14)
plt.ylabel(r"$\alpha'$", fontsize = 18)
# plt.yticks([0,5,10,15,20,25,30,35,40,45,50])
plt.show()

# COMMAND ----------


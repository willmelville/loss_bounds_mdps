# Databricks notebook source
# MAGIC %sql
# MAGIC update sandbox.wmelville.mdp_full_pitcher_nodes
# MAGIC set value = new_value,
# MAGIC epsilon = new_epsilon;
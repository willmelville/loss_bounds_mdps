# Databricks notebook source
# MAGIC %sql
# MAGIC update sandbox.wmelville.mdp_full_chance_nodes
# MAGIC set value = new_value, epsilon = new_epsilon;
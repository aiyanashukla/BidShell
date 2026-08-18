# BidShield | Online Auction Fraud Detection

A machine learning system for detecting potential shill bidders in online auctions using behavioral feature engineering, Principal Component Analysis, Logistic Regression, and Decision Trees.

## Problem

Shill bidding is a form of auction fraud where fake bids are placed to artificially increase an item's final price. Because fraudulent bidding can resemble normal competitive behavior, identifying suspicious bidders requires analyzing patterns across their bidding activity.

BidShield uses behavioral features from real auction data to classify bidders as legitimate or potential shill bidders.

## Dataset

The project uses the [UCI Shill Bidding Dataset](https://archive.ics.uci.edu/dataset/562/shill+bidding+dataset), containing real eBay auction records.

| Property | Value |
|---|---:|
| Records | 6,321 |
| Features | 13 |
| Legitimate | 5,646 (89.3%) |
| Shill | 675 (10.7%) |
| Missing values | 0 |

## Approach

```text
Auction Data
     ↓
Data Cleaning
     ↓
Behavioral Feature Engineering
     ↓
Feature Scaling
     ↓
PCA Analysis
     ↓
Classification
 ┌─────────────────┐
 │ Logistic        │
 │ Regression      │
 └─────────────────┘
 ┌─────────────────┐
 │ Decision Tree   │
 └─────────────────┘
     ↓
Model Evaluation

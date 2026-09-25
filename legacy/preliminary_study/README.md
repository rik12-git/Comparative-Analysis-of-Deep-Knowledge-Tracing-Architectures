# Comparative Analysis of Deep Knowledge Tracing Architectures

This repository contains benchmarking experiments for several **deep learning based Knowledge Tracing (KT) models** using the implementation provided in the original repository:

Original implementation:  
https://github.com/hcnoh/knowledge-tracing-collection-pytorch

The goal of this project is to **empirically compare the performance of different KT architectures across multiple educational datasets.**

---

## Implemented Models

The following Knowledge Tracing models are evaluated:

- Deep Knowledge Tracing (DKT)
- Dynamic Key-Value Memory Networks (DKVMN)
- Self-Attentive Knowledge Tracing (SAKT)

---

## Datasets

The experiments use the following datasets commonly used in KT research:

- ASSISTments 2009
- ASSISTments 2015
- Algebra 2005–2006
- Statics 2011

Datasets should be placed in a new folder /datasets

3 Tests have been completed till now which are :

a) Experiment 1 - Noise Robustness Test 
Experimental Setup : Randomly flip a fraction alpha(α) of correctness labels


b) Experiment 2 - Truncation Test
Experimental Setup : Truncate each student sequence to first k interactions

c) Experiment 3 - Forgetting Test
Insert k dummy interactions: (q,r )= (0,0) to simulate a break
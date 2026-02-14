# File Structure of 'main.py' for different objectives:

       ├── black_mamba.py:                    the orignal file for eating detection
       
       ├── black_mamba_modified.py:           the revised version of 'black_mamba.py', which fixes some bug in it.
       
       ├── ragdoll_cat_halfway_food.py:       use the features coming from black_mamba_modified.py, reproduce the method of a paper.
       
       ├── ragdoll_cat_chewtimes.py:          used to predict the chewtimes for the mouthful period
       
       ├── ragdoll_cat_halfway_chewtimes.py:  used to predict the chewtimes for the mouthful period based on the features coming from the ragdoll_cat_chewtimes.py
       
       ├── *** All of the above scripts are out-of-date, the following scripts are important ***
       
       ├── orange_kitten.py:                  used to extract features for one-minute-window data, which is used to predict chewnumber. 
       
       ├── orange_kitten_halfway.py:          used to predict the chewnumber of one-minute.
       
       ├── white_kitten.py:                   used to extract the features for 'white_kitten_halfway_eat.py' or 'white_kitten_halfway_food2.py' 
       
       ├── white_kitten_halfway_eat.py:       used to predict the eating-event
       
       ├── white_kitten_halfway_food2.py:     used to predict the food type
       
       ├── white_kitten_halfway(temporarily_abandoned).py:     used to predict the food type based on the eat-prediction
       
       ├── white_kitten_scale.py:             used to extract the features for 'white_kitten_scale_halfway.py'
       
       ├── white_kitten_scale_halfway.py:     used to estimate the weight_change
       
       ├── feature_research.py:               used to plot the different acoustical features

# How to use it:

   ## Food-type (Eat/No-eat) classification:

       1.feature extraction
       Use white_kitten.py -> the script on the server to extract the original tsfresh library features.
                            -> the script on the laptop to extract the acoustical features.
                            OUTPUT>>> 'cat_food/kitten/*p' 

       2.Eat/No-eat classification
       Use white_kitten_halfway_eat.py 
                            --- line 52 : > removePersonlist=[] 
                                        |> session1,session2 could be considered having the different <id>
                                          The experiment data, whose <id> occurs in the 'removePersonlist', would be removed for our algorithm
                            OUTPUT>>> 'result/eat/*p' 
       3.Food-type classification
       Use white_kitten_halfway_food.py
                            --- line 52 : > removePersonlist=[]
                                        |> session1,session2 could be considered having the different <id>
                            --- line 115/line125: > USE_RFE_FOR_FOOD=True, BALANCE_TRAIN=False, PERSONALITY=False
                                          USE_RFE_FOR_FOOD: If True then use rfe to select features; If False then use the method coming from the paper [0].
                                          BALANCE_TRAIN: If True, use the train set whose different corresponding label quantity would be the same.
                                          PERSONALITY: If True, use PERSONALITY model.

                            OUTPUT>>> 'result/food/*p' 

       [0]Amft, Oliver, Martin Kusserow, and Gerhard Tröster. "Bite weight prediction from acoustic recognition of chewing." IEEE Trans. Biomed. Engineering 56.6 (2009): 1663-1672.

   ## Scale weight-change estimation:
       
       1.feature extraction
       Use white_kitten_scale.py 
                            -> the script on the server to extract the original tsfresh library features.
                            -> the script on the laptop to extract the acoustical features.
                            OUTPUT>>> 'cat_food/kitten_scale/*p' 

       2.Scale_weight estimation
       Use white_kitten_halfway_eat.py 
                            --- line 52 : > removePersonlist=[] 
                                         |> session1,session2 could be considered having the same <id> !!!
                                          The experiment data, whose <id> occurs in the 'removePersonlist', would be removed for our algorithm
                            --- line 102: > PERSONALITY=False
                            OUTPUT>>> 'result/kitten_scale/*p' 

   ## Chewnumber estimation:
       
       1.feature extraction
       Use orange_kitten.py 
                            -> the script on the server to extract the original tsfresh library features.
                            OUTPUT>>> 'cat_food/orange_kitten/*p' 

       2.chewnumber estimation
       Use orange_kitten_halfway.py 
                            --- line 58 : > removePersonlist=[] 
                                        |> session1,session2 could be considered having the different <id>
                                          The experiment data, whose <id> occurs in the 'removePersonlist', would be removed for our algorithm
                            --- line 57: > ONLY_CHEW = True
                                          Train set only includes the eating data.
                            OUTPUT>>> 'result/chewnumber/*p' 



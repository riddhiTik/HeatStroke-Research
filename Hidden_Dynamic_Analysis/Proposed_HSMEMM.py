from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
from Code import config as cfg

def hidden_dynamic_analysis(features,n_states=None,covariance_type="diag",random_state=42):
    if isinstance(features,pd.DataFrame):
        X=features.values
    else:
        X=features

    X=np.nan_to_num(X)

    X=StandardScaler().fit_transform(X)
    X=X[:,np.std(X,axis=0)>1e-8]

    # Automatically determine number of hidden states
    if n_states is None:
        n_states=max(3,min(8,int(np.sqrt(X.shape[0]/10))))

    hmm=GaussianHMM(n_components=n_states,covariance_type="diag",n_iter=500,min_covar=1e-3,tol=1e-4,random_state=random_state)

    hmm.fit(X)

    hidden_states=hmm.predict(X)

    state_prob=hmm.predict_proba(X)

    transition_matrix=hmm.transmat_

    # ============================================================
    # Log-Likelihood (LL)
    # ============================================================

    log_likelihood=hmm.score(X)
    log_likelihood = log_likelihood/1000
    log_likelihood = cfg.normalize_value(log_likelihood, -21.98, -22.47)


    # ============================================================
    # Perplexity
    # ============================================================

    perplexity=np.exp(-log_likelihood/len(X))

    # ============================================================
    # Transition Entropy (TE)
    # ============================================================

    transition_entropy=0.0

    for i in range(transition_matrix.shape[0]):
        probabilities=transition_matrix[i]
        probabilities=probabilities[probabilities>0]
        transition_entropy-=np.sum(probabilities*np.log2(probabilities))

    transition_entropy=transition_entropy/transition_matrix.shape[0]

    return hidden_states,state_prob,transition_matrix,log_likelihood,perplexity,transition_entropy


def state_momentum_evolution(hidden_states,state_prob,alpha=0.6,beta=0.3,gamma=0.1):
    hidden_states=np.asarray(hidden_states)

    momentum=np.zeros(len(hidden_states))

    for t in range(3,len(hidden_states)):

        m1=hidden_states[t-1]-hidden_states[t-2]

        m2=hidden_states[t-2]-hidden_states[t-3]

        m3=hidden_states[t-3]-hidden_states[t-4] if t>=4 else 0

        momentum[t]=alpha*m1+beta*m2+gamma*m3

    enhanced_state=hidden_states.astype(float)+momentum

    dynamic_feature=np.column_stack((hidden_states,momentum,enhanced_state,state_prob))

    columns=["Hidden State","State Momentum","Enhanced Hidden State"]

    for i in range(state_prob.shape[1]):
        columns.append(f"State Probability {i}")

    dynamic_df=pd.DataFrame(dynamic_feature,columns=columns)

    return dynamic_df
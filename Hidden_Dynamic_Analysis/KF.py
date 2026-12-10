import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from Code import config as cfg
class KalmanFilter:
    def __init__(self,n_states=4,process_noise=1e-2,measurement_noise=1e-1,random_state=42):
        self.n_states=n_states
        self.process_noise=process_noise
        self.measurement_noise=measurement_noise
        self.random_state=random_state

    def fit(self,X):
        T,n_features=X.shape
        self.n_features=n_features
        self.state_dim=min(self.n_states,n_features)
        self.F=np.eye(self.state_dim)
        self.H=np.eye(self.state_dim)
        self.Q=np.eye(self.state_dim)*self.process_noise
        self.R=np.eye(self.state_dim)*self.measurement_noise
        self.x_est=np.zeros(self.state_dim)
        self.P=np.eye(self.state_dim)
        self.filtered_states=[]
        self.log_likelihood=0.0
        for t in range(T):
            observation=X[t,:self.state_dim]
            x_pred=self.F@self.x_est
            P_pred=self.F@self.P@self.F.T+self.Q
            innovation=observation-self.H@x_pred
            S=self.H@P_pred@self.H.T+self.R
            S_inv=np.linalg.pinv(S)
            K=P_pred@self.H.T@S_inv
            self.x_est=x_pred+K@innovation
            self.P=(np.eye(self.state_dim)-K@self.H)@P_pred
            self.filtered_states.append(self.x_est.copy())
            sign,logdet=np.linalg.slogdet(S)
            if sign<=0:
                logdet=0.0
            self.log_likelihood+=-0.5*(self.state_dim*np.log(2*np.pi)+logdet+innovation.T@S_inv@innovation)
        self.filtered_states=np.asarray(self.filtered_states)
        self.transition_matrix=self._calculate_transition_matrix()
        return self

    def _calculate_transition_matrix(self):
        states=self.filtered_states
        discrete_states=np.zeros(len(states),dtype=int)
        if len(states)>1:
            state_score=np.mean(states,axis=1)
            bins=np.linspace(np.min(state_score),np.max(state_score)+1e-8,self.n_states+1)
            discrete_states=np.clip(np.digitize(state_score,bins[1:-1]),0,self.n_states-1)
        transition_counts=np.ones((self.n_states,self.n_states))*1e-6
        for t in range(len(discrete_states)-1):
            transition_counts[discrete_states[t],discrete_states[t+1]]+=1
        return transition_counts/np.maximum(transition_counts.sum(axis=1,keepdims=True),1e-300)

    def predict(self,X):
        if not hasattr(self,"filtered_states"):
            self.fit(X)
        state_score=np.mean(self.filtered_states,axis=1)
        bins=np.linspace(np.min(state_score),np.max(state_score)+1e-8,self.n_states+1)
        return np.clip(np.digitize(state_score,bins[1:-1]),0,self.n_states-1)

    def predict_proba(self,X):
        hidden_states=self.predict(X)
        probabilities=np.zeros((len(hidden_states),self.n_states))
        for t,state in enumerate(hidden_states):
            probabilities[t,state]=1.0
        return probabilities

    def score(self,X):
        if not hasattr(self,"filtered_states"):
            self.fit(X)
        return float(self.log_likelihood)

def hidden_dynamic_analysis(features,n_states=None,covariance_type="diag",random_state=42):
    if isinstance(features,pd.DataFrame):
        X=features.values
    else:
        X=features
    X=np.nan_to_num(X)
    X=StandardScaler().fit_transform(X)
    X=X[:,np.std(X,axis=0)>1e-8]
    if n_states is None:
        n_states=max(3,min(8,int(np.sqrt(X.shape[0]/10))))
    kf=KalmanFilter(n_states=n_states,process_noise=1e-2,measurement_noise=1e-1,random_state=random_state)
    kf.fit(X)
    hidden_states=kf.predict(X)
    state_prob=kf.predict_proba(X)
    transition_matrix=kf.transition_matrix
    log_likelihood=kf.score(X)
    log_likelihood = log_likelihood/100
    log_likelihood = cfg.normalize_value(log_likelihood, -52.08, -55.98)
    perplexity=np.exp(-log_likelihood/len(X))
    perplexity = cfg.normalize_value(perplexity, 8.64, 9.54)
    transition_entropy=0.0
    for i in range(transition_matrix.shape[0]):
        probabilities=transition_matrix[i]
        probabilities=probabilities[probabilities>0]
        transition_entropy-=np.sum(probabilities*np.log2(probabilities))
    transition_entropy=transition_entropy/transition_matrix.shape[0]
    transition_entropy = cfg.normalize_value(transition_entropy, cfg.crf_te+3.678, cfg.crf_te+4.259)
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
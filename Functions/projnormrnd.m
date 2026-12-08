function [x] = projnormrnd(mu,Sigma,n)

x0=mvnrnd(mu,Sigma,n);

xnorm=vecnorm(x0,2,2);

x=x0./xnorm;
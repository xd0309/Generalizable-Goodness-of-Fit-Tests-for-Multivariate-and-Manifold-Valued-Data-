function [mu, sigma] = estimatePJN(x,xnorm)
% Estimates the parameters of a projected normal distribution onto a k-dimensional subspace from an input n by p random variable X
% Inputs:
%   - X: n by p random variable
%   - k: desired dimension for projection
% Outputs:
%   - mu_proj: projected mean vector of size k by 1
%   - sigma_proj: projected covariance matrix of size k by k


x0 = x.*xnorm;
% Compute the sample mean
mu = mean(x0);

% Compute the sample covariance matrix
sigma = cov(x0,1);

end
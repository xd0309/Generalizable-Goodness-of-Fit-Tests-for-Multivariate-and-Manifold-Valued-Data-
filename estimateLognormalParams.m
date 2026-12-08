
function [mu, sigma] = estimateLognormalParams(X)
    % X is a p by p by n matrix of lognormal-distributed random variables
    
    % Validate the input
    if ndims(X) ~= 3
        error('Input must be a p by p by n matrix.');
    end
    
    % Flatten the matrix to a vector since we're interested in the distribution of individual elements
    X_flattened = X(:);
    
    % Transform the sample using the natural logarithm
    logSample = log(X_flattened);
    
    % Remove any -Inf values that might result from taking the log of 0
    logSample = logSample(~isinf(logSample));
    
    % Estimate the parameters of the underlying normal distribution
    mu = mean(logSample,3);
    sigma = std(logSample);
    
    % Display the estimated parameters
%     disp(['Estimated mu: ', num2str(mu)]);
%     disp(['Estimated sigma: ', num2str(sigma)]);
end
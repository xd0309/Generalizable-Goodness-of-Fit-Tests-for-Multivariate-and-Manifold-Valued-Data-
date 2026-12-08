function cov_matrix = estimate_lognormal_covariance(lognormal_sample)
    % Reshape the lognormal sample data
    [p, ~, n] = size(lognormal_sample);
    reshaped_data = reshape(lognormal_sample, [p*n, p]);

    % Compute the mean of the log-transformed data
    log_mean = mean(log(reshaped_data));

    % Compute the covariance matrix of the log-transformed data
    centered_data = log(reshaped_data) - log_mean;
    cov_matrix = (centered_data' * centered_data) / (p*n - 1);
end
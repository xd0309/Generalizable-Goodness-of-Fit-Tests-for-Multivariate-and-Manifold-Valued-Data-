function [Vopt, optimal_df] = estimate_wishart_mle(Xvl)
    % Calculate the mean of the data
    Mean = mean(Xvl, 3);

    % Define the range of degrees of freedom to iterate over
    dfpos = 1:100;

    % Initialize variables
    loglik = -1e200 * ones(length(dfpos), 1);
    Likelyhood = zeros(1, size(Xvl, 3));

    % Iterate over each degree of freedom value
    for df_ = dfpos
        Scale = Mean / df_;
        V11 = Scale(1, 1);
        V12 = Scale(1, 2);
        V21 = Scale(2, 1);
        V22 = Scale(2, 2);
        V = [V11, V12; V21, V22];

        for ind = 1:size(Xvl, 3)
            Likelyhood(ind) = LL_le(V, Xvl(:,:,ind), df_, 2);
        end

        loglik(df_) = sum(Likelyhood);
    end

    % Find the maximum log-likelihood and its index
    [~, mlind] = max(real(loglik));
    
    % Calculate the optimal scale matrix based on the mean and the optimal degree of freedom
    Vopt = Mean / dfpos(mlind);
    
    % Output the optimal scale matrix and the corresponding degree of freedom
    optimal_df = dfpos(mlind);
end
function [L, E_L, Var_L] = knn_test_timing(X2, Y, k)
    % KNN test statistic computation (timing version)
    % X2: testing sample (n2 x d)
    % Y: simulated sample (n2 x d)
    % k: number of neighbors
    
    Z = [X2; Y];
    N = size(Z, 1);
    n2 = size(X2, 1);
    n1 = size(Y, 1);
    
    % Distance matrix
    D = pdist2(Z, Z);
    
    % Find k nearest neighbors
    [~, idx] = sort(D, 2);
    nn_idx = idx(:, 2:k+1);
    
    % Build sparse adjacency matrix
    row_idx = repmat((1:N)', 1, k);
    a = sparse(row_idx(:), nn_idx(:), 1, N, N);
    
    % Compute L
    sample_type = [ones(n2, 1); 2*ones(n1, 1)];
    [i_idx, j_idx, ~] = find(a);
    same_sample = (sample_type(i_idx) == sample_type(j_idx));
    L = sum(same_sample);
    
    % Compute statistics
    d_in = sum(a, 1);
    c_n = sum((d_in - k).^2) / (N * k);
    v_n = sum(sum(a .* a')) / (N * k);
    
    m = (n1*(n1-1) + n2*(n2-1)) / (N-1);
    q = 4*(n1-1)*(n2-1) / ((N-2)*(N-3));
    
    E_L = k * m;
    Var_L = k * (n1*n2/(N-1)) * ( ...
        q * (1 + v_n - 2*k/(N-1)) + ...
        (1 - q) * c_n ...
    );
end
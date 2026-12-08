function [reject, Eorigin, E] = etest_optimized(x, y, A, alpha)
    % Get original E stat
    n = size(x, 1); % size of original sample
    m = size(y, 1); % size of simulation sample
    w = [x; y]; % combine two samples
    
    % Compute distance matrix more efficiently
    D = squareform(pdist(w));
    
    % Calculate original E statistic
    Dx = D(1:n, 1:n);
    Dy = D(n+1:end, n+1:end);
    Dxy = D(1:n, n+1:end);
    
    Dxsum = sum(Dx(:));
    Dysum = sum(Dy(:));
    Dxysum = sum(Dxy(:));
    
    Eorigin = (2*Dxysum)/(m*n) - Dxsum/(n^2) - Dysum/(m^2);
    
    % Permutation part - optimized
    Eperm = zeros(A, 1);
    total_elements = n + m;
    idx = 1:total_elements;
    
    for i = 1:A
        % Generate random permutation
        perm = randperm(total_elements);
        
        % Permute the distance matrix
        Dperm = D(perm, perm);
        
        % Extract submatrices
        Dx_perm = Dperm(1:n, 1:n);
        Dy_perm = Dperm(n+1:end, n+1:end);
        Dxy_perm = Dperm(1:n, n+1:end);
        
        % Calculate sums
        Dxsum_perm = sum(Dx_perm(:));
        Dysum_perm = sum(Dy_perm(:));
        Dxysum_perm = sum(Dxy_perm(:));
        
        Eperm(i) = (2*Dxysum_perm)/(m*n) - Dxsum_perm/(n^2) - Dysum_perm/(m^2);
    end
    
    % Construct permutation distribution and test
    E = prctile(Eperm, 100*(1-alpha));
    reject = Eorigin > E;
end
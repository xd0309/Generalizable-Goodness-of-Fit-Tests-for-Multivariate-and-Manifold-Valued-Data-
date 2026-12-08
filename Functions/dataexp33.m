function [Rexpmat] = dataexp(Y);
% This function takes a data set of nobs 2 by 2 symmetric matrices stored as 
% an n by 3 matrix of vectorized observations, transforms them back into
% matrix form, and calculates the matrix exponential of each observation.

[nobs,d1]=size(Y);

R1c=mat2cell(Y,ones(1,nobs));


% These lines of code unvectorize the observations, while keeping them
% stored in a cell array
Unv=[1 0 0 0 0 0 0 0 0
 0 0 0 0 1 0 0 0 0
 0 0 0 0 0 0 0 0 1
 0 1/sqrt(2) 0 1/sqrt(2) 0 0 0 0 0
 0 0 1/sqrt(2) 0 0 0 1/sqrt(2) 0 0
 0 0 0 0 0 1/sqrt(2) 0 1/sqrt(2) 0];
AllUnv=cellfun(@(r1c) reshape(Unv'*r1c',[3,3]),R1c,'UniformOutput',false);

% Calculates the matrix exponential for all observations as one giant block
% diagonal matrix
Allmat=blkdiag(AllUnv{:});
Allexp=expm(Allmat);

% Separates the matrices out into the m observations
blk_nrow = 3;
blk_ncol = 3;  
nblks    = size(Allexp,1) / blk_nrow;      
kmap     = kron(eye(nblks), ones(blk_nrow,blk_ncol));
blk_list = Allexp(kmap ~= 0);
Rexpmat        = reshape(blk_list,blk_nrow,blk_ncol,size(Allexp,1)/blk_nrow);

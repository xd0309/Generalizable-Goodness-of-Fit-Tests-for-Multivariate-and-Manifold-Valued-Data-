%This function is used to vectorize a matrix.
function [t] = vecdS(x)
%p = size(x,3);
s = size(x,1);
z = cell(s);
u1 = x(:,:,1);
z{1} = [diag(u1,0);diag(u1,1)];
for j = 2:p
u = x(:,:,j);
for i = 0:s-1
z{j} = [z{j} ; sqrt(2).*diag(u,i)];
end
end
t = cell2mat(z);



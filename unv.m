function [m] = unv[e]
E11 = E(1,1);
E22 = E(1,2);
E12 = E(1,3)/sqrt(2);
E21 = E(1,3)/sqrt(2);
m = [E11 E12;E21 E22];
end